//! NABLA attention over spatial 8x8 tiles, with a sliding-window prior.
use super::*;
use crate::nn::read_parameter;
use nxrt_ir::TensorData;

pub struct TileRefiner {
    pub raster: Raster,
    pub time: Mlp,
    pub bias: Parameter,
    pub layers: Vec<Block>,
    pub threshold: f32,
    pub window: [usize; 3],
}

struct Tiles {
    grid: [usize; 3],
    count: usize,
    prior: Value,
    threshold: f32,
}
impl Tiles {
    fn new(
        op: &mut OpBuilder<'_>,
        grid: [usize; 3],
        window: [usize; 3],
        threshold: f32,
    ) -> Result<Self> {
        let count = product(&grid)?;
        // Broadcast three small distance tables instead of storing a square prior.
        let mut prior = None;
        for (axis, size) in grid.into_iter().enumerate() {
            let mut shape = vec![1; 6];
            shape[axis] = size;
            shape[axis + 3] = size;
            op.check_inline_budget(size * size)?;
            let bytes = (0..size * size)
                .map(|i| u8::from((i / size).abs_diff(i % size) <= window[axis] / 2))
                .collect();
            let bank = op.constant(&TensorData::from_raw(DataType::Bool, shape, bytes))?;
            prior = Some(match prior {
                None => bank,
                Some(v) => op.onnx("And", &[Input::from(&v), (&bank).into()], &[])?,
            });
        }
        let prior = op.reshape_to(&prior.ok_or_else(bad)?, &[count as i64, count as i64])?;
        Ok(Self {
            grid,
            count,
            prior,
            threshold,
        })
    }
    fn reorder(&self, op: &mut OpBuilder<'_>, x: Value, pack: bool) -> Result<Value> {
        let [t, h, w] = self.grid.map(|n| n as i64);
        let dims = if pack {
            [0, t, h, 8, w, 8, -1]
        } else {
            [0, t, h, w, 8, 8, -1]
        };
        let x = op.reshape_to(&x, &dims)?;
        let x = op.transpose(&x, &[0, 1, 2, 4, 3, 5, 6])?;
        op.reshape_to(&x, &[0, self.count as i64 * 64, -1])
    }
    fn mean(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        let x = op.reshape_to(x, &[0, 0, self.count as i64, 64, -1])?;
        op.onnx(
            "ReduceMean",
            &[(&x).into(), Input::Ints(&[3])],
            &[("keepdims", Attribute::Int(0))],
        )
    }
    fn mask(
        &self,
        op: &mut OpBuilder<'_>,
        q: &Value,
        k: &Value,
        width: i64,
        batch: usize,
        heads: usize,
    ) -> Result<Value> {
        let n = self.count as i64;
        let q = self.mean(op, q)?;
        let k = self.mean(op, k)?;
        let k = op.transpose(&k, &[0, 1, 3, 2])?;
        let scores = op.matmul(&q, &k)?;
        let scores = op.onnx(
            "Div",
            &[(&scores).into(), Input::F32((width as f32).sqrt())],
            &[],
        )?;
        let prob = op.unary("Softmax", &scores)?;
        // Upstream sorts ascending and retains the crossing element.
        let [vals, indices] = op
            .onnx_multi(
                "TopK",
                2,
                &[(&prob).into(), Input::Ints(&[n])],
                &[
                    ("largest", Attribute::Int(0)),
                    ("sorted", Attribute::Int(1)),
                ],
            )?
            .try_into()
            .map_err(|_| bad())?;
        let cumulative = op.onnx("CumSum", &[(&vals).into(), Input::I64(-1)], &[])?;
        // Every column is overwritten exactly once by this permutation.
        let mass = op.onnx(
            "ScatterElements",
            &[(&prob).into(), (&indices).into(), (&cumulative).into()],
            &[("axis", Attribute::Int(-1))],
        )?;
        let keep = op.onnx(
            "GreaterOrEqual",
            &[(&mass).into(), Input::F32(1. - self.threshold)],
            &[],
        )?;
        let keep = op.onnx("Or", &[(&keep).into(), (&self.prior).into()], &[])?;
        // Each query tile becomes one GQA head. Its 64 queries share a
        // single visibility row, and all groups reuse the same K/V heads.
        let count = heads as i64 * n;
        let keep = op.reshape_to(&keep, &[0, count, n, 1])?;
        let keep = op.onnx(
            "Expand",
            &[(&keep).into(), Input::Ints(&[batch as i64, count, n, 64])],
            &[],
        )?;
        op.reshape_to(&keep, &[0, count, 1, n * 64])
    }
    fn run(
        &self,
        op: &mut OpBuilder<'_>,
        qkv: [Value; 3],
        attn: &JointAttention,
        batch: usize,
    ) -> Result<Value> {
        let [q, k, v] = qkv;
        let q = attn.rotate(op, &q)?;
        let k = attn.rotate(op, &k)?;
        let n = self.count as i64;
        let heads = attn.heads as i64;
        let mask = self.mask(op, &q, &k, attn.width, batch, attn.heads)?;
        let q = op.reshape_to(&q, &[0, heads * n, 64, attn.width])?;
        let y = sdpa(
            op,
            &q,
            &k,
            &v,
            SdpaOptions {
                layout: SdpaLayout::ExplicitHeads,
                mask: Some(&mask),
                scale: None,
                right_aligned_causal: None,
            },
        )?;
        let y = op.reshape_to(&y, &[0, heads, n * 64, attn.width])?;
        let y = op.transpose(&y, &[0, 2, 1, 3])?;
        op.reshape_to(&y, &[0, n * 64, -1])
    }
}
impl TileRefiner {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let r = &self.raster;
        let grid = r.grid()?;
        let [t, h, w] = grid;
        let d = r.input.output_width();
        if self.layers.is_empty()
            || grid.iter().any(|&n| n > 128)
            || !h.is_multiple_of(8)
            || !w.is_multiple_of(8)
            || self.window.iter().any(|n| n.is_multiple_of(2))
            || !(0.0..=1.0).contains(&self.threshold)
        {
            return Err(bad());
        }
        let blocks = [t, h / 8, w / 8];
        let full =
            self.threshold == 1. || blocks.iter().zip(self.window).all(|(&n, k)| n <= k / 2 + 1);
        let mut g = GraphBuilder::new(limits);
        let sample = r.sample(&mut g)?;
        let time = g.input("timestep", F, vec![r.batch.into()])?;
        let op = &mut g.ops();
        let time = timestep(op, &self.time, time)?;
        let bias = read_parameter(op, &self.bias, F)?;
        let time = op.add(&time, &bias)?;
        let time = Activation::Silu.forward(op, time)?;
        let mut x = r.project(op, sample, grid)?;
        let tiles = if full {
            None
        } else {
            let count = product(&blocks)?;
            product(&[r.batch, d / r.axes.iter().sum::<usize>(), count, count, 64])?;
            let tiles = Tiles::new(op, blocks, self.window, self.threshold)?;
            x = tiles.reorder(op, x, true)?;
            Some(tiles)
        };
        let positions = r.attention(op, grid, |i| {
            if full {
                [i / (h * w), (i / w) % h, i % w]
            } else {
                let tile = i / 64;
                [
                    i / (h * w),
                    (tile / (w / 8)) % (h / 8) * 8 + (i / 8) % 8,
                    tile % (w / 8) * 8 + i % 8,
                ]
            }
        })?;
        for layer in &self.layers {
            let (y, params) = if let Some(tiles) = &tiles {
                let params: [Value; 6] = modulate(op, &layer.modulation, &time, d)?;
                let y = affine(op, &x, &params[0], &params[1], EPS)?;
                let qkv = positions.project(op, &layer.attention.stream, &y)?;
                let y = tiles.run(op, qkv, &positions, r.batch)?;
                let y = layer.attention.output.forward(op, y)?;
                (residual(op, &x, &params[2], y)?, params)
            } else {
                layer.start::<6>(op, &x, &time, &positions)?
            };
            x = layer.finish(op, y, &params[3..])?;
        }
        if let Some(tiles) = tiles {
            x = tiles.reorder(op, x, false)?;
        }
        let y = r.restore(op, x, &time, grid)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
