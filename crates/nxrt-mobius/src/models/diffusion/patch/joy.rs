//! Dual-stream editing with fused QKV and per-item 3D positions.
use super::super::flow::{HeadNorm, JointAttention, JointGrid};
use super::*;

pub struct Stream {
    pub table: Parameter,
    pub qkv: Linear,
    pub norms: HeadNorm,
    pub projection: Linear,
    pub ff: Mlp,
}

impl Stream {
    fn finish(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        y: Value,
        params: &[Value; 6],
    ) -> Result<Value> {
        let y = self.projection.forward(op, y)?;
        let x = residual(op, &x, &params[2], y)?;
        let y = affine(op, &x, &params[3], &params[4], 1e-6)?;
        let y = self.ff.forward(op, y)?;
        residual(op, &x, &params[5], y)
    }
}

pub enum EditLayout {
    /// NCTHW latents, with an optional item dimension after batch.
    Dense {
        batch: usize,
        items: Option<usize>,
        extent: [usize; 3],
        rotate_text: bool,
    },
    /// Separate patch grids per sample, target followed by references.
    Packed {
        capacity: usize,
        grids: Vec<Vec<[usize; 3]>>,
        masked: bool,
    },
}
pub struct Editor {
    pub layout: EditLayout,
    pub channels: usize,
    pub out: usize,
    pub patch: [usize; 3],
    pub text_tokens: usize,
    pub heads: usize,
    pub axes: [usize; 3],
    pub theta: f64,
    pub input: [Parameter; 2],
    pub time: Mlp,
    pub modulation: Linear,
    pub caption: Mlp,
    pub layers: Vec<[Stream; 2]>,
    pub output: Linear,
}

fn bad() -> crate::MobiusError {
    invalid("invalid editing grid, patch capacity or attention geometry")
}
fn product(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .filter(|&v| v > 0 && v <= isize::MAX as usize)
        .ok_or_else(bad)
}

impl Editor {
    fn attention(
        &self,
        op: &mut OpBuilder<'_>,
        [b, n, groups]: [usize; 3],
        extent: [usize; 3],
        mask: Option<Value>,
    ) -> Result<JointAttention> {
        let p = self.patch;
        let t = self.text_tokens;
        let seq = n + t;
        let grid = JointGrid {
            batch: b,
            text: t,
            heads: self.heads,
            axes: self.axes,
            rows: extent[1] / p[1],
            columns: extent[2] / p[2],
        };
        Ok(match &self.layout {
            EditLayout::Dense { rotate_text, .. } => {
                let rows = grid.rows;
                let cols = grid.columns;
                let frames = extent[0] / p[0];
                let total = frames * groups;
                let start = total.max(rows).max(cols);
                grid.continuous_attention(op, F, self.theta, seq, |i| {
                    if i >= n {
                        return if *rotate_text {
                            [(start + (i - n)) as f64; 4]
                        } else {
                            [0.; 4]
                        };
                    }
                    // The reference moves the target to the front and undoes that
                    // permutation after attention. Assign its coordinates in place.
                    let frame = (i / (rows * cols) + frames) % total;
                    [
                        frame as f64,
                        ((i / cols) % rows) as f64,
                        (i % cols) as f64,
                        0.,
                    ]
                })?
            }
            EditLayout::Packed { grids, .. } => {
                // Index one range per item, without materializing a coordinate tensor.
                let ranges = grids
                    .iter()
                    .map(|items| {
                        let mut start = 0;
                        let mut time = 0;
                        items
                            .iter()
                            .map(|&[f, h, w]| {
                                let r = (start, time, h, w);
                                start += f * h * w;
                                time += f;
                                (start, r)
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let coords = |batch: usize, i: usize| {
                    let row = &ranges[batch];
                    let Some(&(_, (start, time, h, w))) =
                        row.get(row.partition_point(|&(end, _)| end <= i))
                    else {
                        return [0.; 4];
                    };
                    let j = i - start;
                    [
                        (time + j / (h * w)) as f64,
                        ((j / w) % h) as f64,
                        (j % w) as f64,
                        0.,
                    ]
                };
                let attn = if grids.iter().all(|row| row == &grids[0]) {
                    grid.continuous_attention(op, F, self.theta, seq, |i| coords(0, i))?
                } else {
                    grid.batched_attention(op, F, self.theta, seq, coords)?
                };
                let mask = mask
                    .map(|m| -> Result<_> {
                        op.check_inline_budget(b * n)?;
                        let mut valid = vec![0u8; b * n];
                        for (row, ranges) in valid.chunks_exact_mut(n).zip(&ranges) {
                            row[..ranges.last().ok_or_else(bad)?.0].fill(1);
                        }
                        let valid =
                            op.constant(&TensorData::from_raw(DataType::Bool, vec![b, n], valid))?;
                        let m = op.onnx(
                            "Concat",
                            &[(&valid).into(), (&m).into()],
                            &[("axis", Attribute::Int(1))],
                        )?;
                        unsqueeze(op, &m, &[1, 2])
                    })
                    .transpose()?;
                attn.with_mask(mask)
            }
        })
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let (c, out, p, t, d) = (
            self.channels,
            self.out,
            self.patch,
            self.text_tokens,
            self.modulation.input_width(),
        );
        let volume = product(&p)?;
        let head = self
            .axes
            .into_iter()
            .try_fold(0usize, usize::checked_add)
            .ok_or_else(bad)?;
        if product(&[self.heads, head])? != d
            || self.layers.is_empty()
            || t == 0
            || product(&[volume, out])? != self.output.output_width()
        {
            return Err(bad());
        }
        let mut g = GraphBuilder::new(limits);
        let (b, n, groups, extent, mut shape, masked) = match &self.layout {
            EditLayout::Dense {
                batch,
                items,
                extent,
                ..
            } => {
                let k = items.unwrap_or(1);
                if (k > 1 && p[0] != 1) || (0..3).any(|i| !extent[i].is_multiple_of(p[i])) {
                    return Err(bad());
                }
                let [f, h, w] = *extent;
                let mut shape = vec![*batch, c, f, h, w];
                if items.is_some() {
                    shape.insert(1, k);
                }
                (
                    *batch,
                    product(&[k, f, h, w])? / volume,
                    k,
                    *extent,
                    shape,
                    false,
                )
            }
            EditLayout::Packed {
                capacity,
                grids,
                masked,
            } => {
                for sample in grids {
                    if sample.is_empty() || sample.len() > *capacity {
                        return Err(bad());
                    }
                    let mut remaining = *capacity;
                    for grid in sample {
                        remaining = remaining.checked_sub(product(grid)?).ok_or_else(bad)?;
                    }
                }
                (
                    grids.len(),
                    *capacity,
                    *capacity,
                    p,
                    vec![grids.len(), *capacity, c, p[0], p[1], p[2]],
                    *masked,
                )
            }
        };
        let seq = n.checked_add(t).ok_or_else(bad)?;
        product(&[b, n, volume, c.max(out), 4])?;
        product(&[b, seq, d.max(self.caption.input_width()), 4])?;
        let sample = g.input("sample", F, shape.iter().copied().map(Into::into).collect())?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), t.into(), self.caption.input_width().into()],
        )?;
        let time = g.input("timestep", F, vec![b.into()])?;
        let mask = masked
            .then(|| {
                g.input(
                    "encoder_hidden_states_mask",
                    DataType::Bool,
                    vec![b.into(), t.into()],
                )
            })
            .transpose()?;
        let op = &mut g.ops();
        let [f, h, w] = extent.map(|v| v as i64);
        let sample = op.reshape_to(&sample, &[-1, c as i64, f, h, w])?;
        let x = video::project(op, sample, [&self.input[0], &self.input[1]], p)?;
        let mut x = op.reshape_to(&x, &[b as i64, n as i64, d as i64])?;
        let time = TimeFeatures {
            width: self.time.input_width(),
            frequency_shift: 0.,
            max_period: 10000.,
            cosine_first: true,
        }
        .forward(op, time)?;
        let time = self.time.forward(op, time)?;
        let time = Activation::Silu.forward(op, time)?;
        let time = self.modulation.forward(op, time)?;
        let time = op.reshape_to(&time, &[0, 6, d as i64])?;
        let mut text = self.caption.forward(op, text)?;
        let attention = self.attention(op, [b, n, groups], extent, mask)?;
        for (index, [img, txt]) in self.layers.iter().enumerate() {
            let a = table::<6>(op, &img.table, &time, d, false)?;
            let xi = affine(op, &x, &a[0], &a[1], 1e-6)?;
            // The final caption contributes to joint attention but no
            // subsequent block consumes its residual or MLP.
            let (xt, update) = if index + 1 == self.layers.len() {
                let table = read_parameter(op, &txt.table, F)?;
                let rows = op.add(&time, &table)?;
                let shift = super::super::flow::slice_axis(op, &rows, 0, 1, 1)?;
                let scale = super::super::flow::slice_axis(op, &rows, 1, 2, 1)?;
                (affine(op, &text, &shift, &scale, 1e-6)?, None)
            } else {
                let z = table::<6>(op, &txt.table, &time, d, false)?;
                (affine(op, &text, &z[0], &z[1], 1e-6)?, Some(z))
            };
            let y = attention
                .fused_streams(op, [(&img.qkv, &img.norms, xi), (&txt.qkv, &txt.norms, xt)])?;
            let yi = if let Some(z) = update {
                let [yi, yt] = op
                    .onnx_multi(
                        "Split",
                        2,
                        &[(&y).into(), Input::Ints(&[n as i64, t as i64])],
                        &[("axis", Attribute::Int(1))],
                    )?
                    .try_into()
                    .map_err(|_| bad())?;
                text = txt.finish(op, text, yt, &z)?;
                yi
            } else {
                super::super::flow::slice_axis(op, &y, 0, n as i64, 1)?
            };
            x = img.finish(op, x, yi, &a)?;
        }
        let x = LayerNorm::without_affine(1e-6, F)?.forward(op, x)?;
        let x = self.output.forward(op, x)?;
        let x = op.reshape_to(
            &x,
            &[-1, (n / groups) as i64, self.output.output_width() as i64],
        )?;
        let x = video::restore(op, x, extent, p, out)?;
        let axis = shape.len() - 4;
        shape[axis] = out;
        let x = op.reshape_to(&x, &shape.into_iter().map(|v| v as i64).collect::<Vec<_>>())?;
        g.output("noise_pred", &x)?;
        g.finish()
    }
}
