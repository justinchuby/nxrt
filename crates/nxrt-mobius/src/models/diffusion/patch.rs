//! Raster patches with class or caption conditioning.
use super::{TimeFeatures, invalid, unsqueeze};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    models::spatial_prompt_encoder::PromptAttention,
    nn::{Activation, LayerNorm, Linear, Mlp, read_parameter, split_last},
};
use nxrt_ir::{Attribute, DataType, Graph, TensorData};
const F: DataType = DataType::Float32;
pub(super) fn modulate<const N: usize>(
    op: &mut OpBuilder<'_>,
    linear: &Linear,
    conditioning: &Value,
    width: usize,
) -> Result<[Value; N]> {
    let y = linear.forward(op, conditioning.clone())?;
    let y = unsqueeze(op, &y, &[1])?;
    split_last(op, &y, &[width; N])?
        .try_into()
        .map_err(|_| invalid("unexpected modulation width"))
}

pub(super) fn affine(
    op: &mut OpBuilder<'_>,
    x: &Value,
    shift: &Value,
    scale: &Value,
    epsilon: f32,
) -> Result<Value> {
    let x = LayerNorm::without_affine(epsilon, F)?.forward(op, x.clone())?;
    let factor = op.onnx("Add", &[scale.into(), Input::F32(1.)], &[])?;
    let y = op.mul(&x, &factor)?;
    op.add(&y, shift)
}

pub(super) fn residual(op: &mut OpBuilder<'_>, x: &Value, gate: &Value, y: Value) -> Result<Value> {
    let delta = op.mul(gate, &y)?;
    op.add(x, &delta)
}

/// Project non-overlapping NCHW patches in raster order.
pub struct PatchGrid {
    pub batch: usize,
    pub channels: usize,
    pub size: usize,
    pub patch: usize,
    pub width: usize,
    pub interpolation: f32,
    pub kernel: Parameter,
    pub bias: Parameter,
}

impl PatchGrid {
    fn embed(&self, op: &mut OpBuilder<'_>, sample: Value) -> Result<Value> {
        let side = self.size / self.patch;
        let count = side * side;
        let d = self.width;
        let bytes = count
            .checked_mul(d)
            .and_then(|n| n.checked_mul(4))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| invalid("patch position cache overflow"))?;
        op.check_inline_budget(bytes)?;
        let kernel = read_parameter(op, &self.kernel, F)?;
        let bias = read_parameter(op, &self.bias, F)?;
        let y = op.onnx(
            "Conv",
            &[(&sample).into(), (&kernel).into(), (&bias).into()],
            &[("strides", Attribute::Ints(vec![self.patch as i64; 2]))],
        )?;
        let y = op.reshape_to(&y, &[0, d as i64, count as i64])?;
        let y = op.transpose(&y, &[0, 2, 1])?;
        // Both axes reuse the same bank. Store all sines before all cosines.
        let stride = d / 2 * 4;
        let mut bank = vec![0u8; side * stride];
        for i in 0..d / 4 {
            let freq = 10000f64.powf(-(i as f64) / (d / 4) as f64);
            for (coordinate, row) in bank.chunks_exact_mut(stride).enumerate() {
                let x = coordinate as f32 / self.interpolation;
                let (sin, cos) = (f64::from(x) * freq).sin_cos();
                for (j, v) in [(i, sin), (i + d / 4, cos)] {
                    row[4 * j..4 * j + 4].copy_from_slice(&(v as f32).to_le_bytes());
                }
            }
        }
        let mut data = Vec::with_capacity(bytes);
        for y in bank.chunks_exact(stride) {
            for x in bank.chunks_exact(stride) {
                data.extend_from_slice(x);
                data.extend_from_slice(y);
            }
        }
        let pos = op.constant(&TensorData::from_raw(F, vec![1, count, d], data))?;
        op.add(&y, &pos)
    }

    fn restore(&self, op: &mut OpBuilder<'_>, rows: Value, channels: usize) -> Result<Value> {
        let side = (self.size / self.patch) as i64;
        let p = self.patch as i64;
        let s = self.size as i64;
        let c = channels as i64;
        let y = op.reshape_to(&rows, &[0, side, side, p, p, c])?;
        let y = op.transpose(&y, &[0, 5, 1, 3, 2, 4])?;
        op.reshape_to(&y, &[0, c, s, s])
    }
}

pub struct PatchBlock {
    pub attention: PromptAttention,
    pub mlp: Mlp,
}
pub struct LabelBlock {
    pub time: Mlp,
    pub classes: Parameter,
    pub modulation: Linear,
}
pub struct CaptionBlock {
    pub table: Parameter,
    pub attention: PromptAttention,
}
pub enum PatchConditioning {
    Labels {
        layers: Vec<LabelBlock>,
        output: Linear,
    },
    Caption {
        tokens: usize,
        channels: usize,
        projection: Mlp,
        time: Mlp,
        modulation: Linear,
        layers: Vec<CaptionBlock>,
        output: Parameter,
    },
}
pub struct PatchTransformer {
    pub grid: PatchGrid,
    pub heads: usize,
    pub epsilon: f32,
    pub blocks: Vec<PatchBlock>,
    pub conditioning: PatchConditioning,
    pub output: Linear,
}

fn table<const N: usize>(
    op: &mut OpBuilder<'_>,
    param: &Parameter,
    rows: &Value,
    d: usize,
) -> Result<[Value; N]> {
    let p = read_parameter(op, param, F)?;
    let y = op.add(rows, &p)?;
    let y = op.reshape_to(&y, &[0, 1, (N * d) as i64])?;
    split_last(op, &y, &[d; N])?
        .try_into()
        .map_err(|_| invalid("invalid modulation table"))
}

impl PatchTransformer {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let grid = &self.grid;
        let d = grid.width;
        let b = grid.batch;
        let n = self.blocks.len();
        let bad = || invalid("invalid patch geometry or conditioning layer count");
        if [b, d, grid.size, grid.patch, grid.channels, self.heads, n].contains(&0)
            || !d.is_multiple_of(4)
            || !d.is_multiple_of(self.heads)
            || !grid.size.is_multiple_of(grid.patch)
            || !grid.interpolation.is_finite()
            || grid.interpolation <= 0.
        {
            return Err(bad());
        }
        let area = grid.patch.checked_mul(grid.patch).ok_or_else(bad)?;
        let channels = self.output.output_width() / area;
        if channels == 0
            || !self.output.output_width().is_multiple_of(area)
            || self.output.input_width() != d
        {
            return Err(bad());
        }
        let check = |dims: &[usize]| {
            dims.iter()
                .try_fold(4usize, |n, &d| n.checked_mul(d))
                .filter(|&n| n <= isize::MAX as usize)
                .ok_or_else(bad)
        };
        check(&[b, grid.size, grid.size, grid.channels.max(channels)])?;
        let side = grid.size / grid.patch;
        check(&[b, side, side, d, 6])?;
        if let PatchConditioning::Caption {
            tokens, channels, ..
        } = &self.conditioning
        {
            check(&[b, *tokens, (*channels).max(d)])?;
        }
        let mut g = GraphBuilder::new(limits);
        let x = g.input(
            "sample",
            F,
            vec![
                b.into(),
                grid.channels.into(),
                grid.size.into(),
                grid.size.into(),
            ],
        )?;
        let t = g.input("timestep", F, vec![b.into()])?;
        let (input, frequency_shift) = match &self.conditioning {
            PatchConditioning::Labels { layers, .. } if layers.len() == n => (
                g.input("class_labels", DataType::Int64, vec![b.into()])?,
                1.,
            ),
            PatchConditioning::Caption {
                layers,
                tokens,
                channels,
                ..
            } if layers.len() == n && *tokens > 0 && *channels > 0 => (
                g.input(
                    "encoder_hidden_states",
                    F,
                    vec![b.into(), (*tokens).into(), (*channels).into()],
                )?,
                0.,
            ),
            _ => return Err(bad()),
        };
        let op = &mut g.ops();
        let mut x = grid.embed(op, x)?;
        let features = TimeFeatures {
            width: 256,
            frequency_shift,
            max_period: 10000.,
            cosine_first: true,
        }
        .forward(op, t)?;
        let mut finish = None;
        let shared = if let PatchConditioning::Caption {
            projection,
            time,
            modulation,
            output,
            ..
        } = &self.conditioning
        {
            let caption = projection.forward(op, input.clone())?;
            let emb = time.forward(op, features.clone())?;
            let rows = unsqueeze(op, &emb, &[1])?;
            finish = Some(table::<2>(op, output, &rows, d)?);
            let activated = Activation::Silu.forward(op, emb)?;
            let values = modulation.forward(op, activated)?;
            Some((caption, op.reshape_to(&values, &[0, 6, d as i64])?))
        } else {
            None
        };
        let heads = self.heads as i64;
        for (index, block) in self.blocks.iter().enumerate() {
            let (params, eps, cross) = match (&self.conditioning, &shared) {
                (PatchConditioning::Labels { layers, output }, None) => {
                    let layer = &layers[index];
                    let time = layer.time.forward(op, features.clone())?;
                    let classes = read_parameter(op, &layer.classes, F)?;
                    let labels = op.onnx("Gather", &[(&classes).into(), (&input).into()], &[])?;
                    let emb = op.add(&time, &labels)?;
                    let emb = Activation::Silu.forward(op, emb)?;
                    if index == 0 {
                        finish = Some(modulate(op, output, &emb, d)?);
                    }
                    (modulate::<6>(op, &layer.modulation, &emb, d)?, 1e-6, None)
                }
                (PatchConditioning::Caption { layers, .. }, Some((caption, rows))) => {
                    let layer = &layers[index];
                    (
                        table(op, &layer.table, rows, d)?,
                        self.epsilon,
                        Some((&layer.attention, caption)),
                    )
                }
                _ => return Err(bad()),
            };
            let [shift, scale, gate, ff_shift, ff_scale, ff_gate] = params;
            let norm = affine(op, &x, &shift, &scale, eps)?;
            let y = block
                .attention
                .forward(op, [&norm, &norm, &norm], heads, None)?;
            x = residual(op, &x, &gate, y)?;
            if let Some((attention, text)) = cross {
                let y = attention.forward(op, [&x, text, text], heads, None)?;
                x = op.add(&x, &y)?;
            }
            let norm = affine(op, &x, &ff_shift, &ff_scale, self.epsilon)?;
            let y = block.mlp.forward(op, norm)?;
            x = residual(op, &x, &ff_gate, y)?;
        }
        let [shift, scale] = finish.ok_or_else(bad)?;
        let x = affine(op, &x, &shift, &scale, 1e-6)?;
        let y = self.output.forward(op, x)?;
        let y = grid.restore(op, y, channels)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
