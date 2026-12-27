//! Dual captions, pooled conditioning and long encoder-to-decoder skips.
use super::*;
use crate::{
    builder::Parameter,
    models::diffusion::{patch::PatchGrid, unsqueeze},
    nn::{LayerNorm, Mlp, read_parameter},
};

pub struct SkipBlock {
    pub skip: Option<(LayerNorm, Linear)>,
    pub norms: [LayerNorm; 3],
    pub shift: Linear,
    pub image: CaptionAttention,
    pub text: CaptionAttention,
    pub ff: Mlp,
}

pub struct SkipDenoiser {
    pub image: PatchGrid,
    pub heads: usize,
    pub lengths: [usize; 2],
    pub padding: Parameter,
    pub text: Mlp,
    pub pool_positions: Parameter,
    pub pool: CaptionAttention,
    pub style: Option<Parameter>,
    pub time: TimeEmbedding,
    pub extra: Mlp,
    pub blocks: Vec<SkipBlock>,
    pub modulation: Linear,
    pub output: Linear,
}

fn concat(op: &mut OpBuilder<'_>, a: &Value, b: &Value, axis: i64) -> Result<Value> {
    op.onnx(
        "Concat",
        &[a.into(), b.into()],
        &[("axis", Attribute::Int(axis))],
    )
}

impl SkipDenoiser {
    fn condition(&self, g: &mut GraphBuilder, t5: &Value) -> Result<Value> {
        let batch = self.image.batch;
        let timestep = g.input("timestep", F, vec![batch.into()])?;
        let op = &mut g.ops();
        // The pooler sees every T5 row, including padding.
        let mean = op.onnx("ReduceMean", &[t5.into(), Input::Ints(&[1])], &[])?;
        let rows = concat(op, &mean, t5, 1)?;
        let positions = read_parameter(op, &self.pool_positions, F)?;
        let rows = op.add(&rows, &positions)?;
        let query = slice(op, &rows, 0, 1)?;
        let pool = JointAttention::without_positions(8, self.text.input_width() / 8);
        let pooled = self.pool.forward(op, &pool, &query, &rows)?;
        let mut extra = op.reshape_to(&pooled, &[0, -1])?;
        if let Some(table) = &self.style {
            let size = g.input("image_meta_size", F, vec![batch.into(), 6usize.into()])?;
            let style = g.input("style", DataType::Int64, vec![batch.into()])?;
            let op = &mut g.ops();
            let size = op.reshape_to(&size, &[-1])?;
            let features = self.time.features.forward(op, size)?;
            let features = op.reshape_to(&features, &[batch as i64, -1])?;
            let table = read_parameter(op, table, F)?;
            let style = op.onnx("Gather", &[(&table).into(), (&style).into()], &[])?;
            extra = concat(op, &extra, &features, 1)?;
            extra = concat(op, &extra, &style, 1)?;
        }
        let op = &mut g.ops();
        let extra = self.extra.forward(op, extra)?;
        let time = self.time.forward(op, timestep)?;
        let sum = op.add(&time, &extra)?;
        Activation::Silu.forward(op, sum)
    }
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let p = self.image.patch;
        let d = self.image.width;
        let b = self.image.batch;
        let [h, w] = self.image.extent;
        if [h, w, b, d].contains(&0)
            || p == 0
            || p > 64
            || !h.is_multiple_of(p)
            || !w.is_multiple_of(p)
            || self.heads == 0
            || !d.is_multiple_of(self.heads)
            || !(d / self.heads).is_multiple_of(4)
            || !self.text.input_width().is_multiple_of(8)
            || self.blocks.is_empty()
            || !self.blocks.len().is_multiple_of(2)
        {
            return Err(invalid("invalid skip denoiser geometry"));
        }
        let [l, r] = self.lengths;
        let sample = g.input(
            "sample",
            F,
            vec![b.into(), self.image.channels.into(), h.into(), w.into()],
        )?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![
                b.into(),
                l.into(),
                self.blocks[0].text.stream.key.input_width().into(),
            ],
        )?;
        let t5 = g.input(
            "encoder_hidden_states_t5",
            F,
            vec![b.into(), r.into(), self.text.input_width().into()],
        )?;
        let mask = g.input(
            "text_embedding_mask",
            DataType::Int64,
            vec![b.into(), l.into()],
        )?;
        let mask5 = g.input(
            "text_embedding_mask_t5",
            DataType::Int64,
            vec![b.into(), r.into()],
        )?;
        let cond = self.condition(&mut g, &t5)?;
        let op = &mut g.ops();
        let t5 = self.text.forward(op, t5)?;
        let text = concat(op, &text, &t5, 1)?;
        let mask = concat(op, &mask, &mask5, 1)?;
        let mask = op.cast(&mask, DataType::Bool)?;
        let mask = unsqueeze(op, &mask, &[2])?;
        let padding = read_parameter(op, &self.padding, F)?;
        let text = op.onnx(
            "Where",
            &[(&mask).into(), (&text).into(), (&padding).into()],
            &[],
        )?;
        let (rows, columns) = (h / p, w / p);
        let grid = JointGrid {
            batch: b,
            text: 0,
            rows,
            columns,
            heads: self.heads,
            axes: [d / self.heads / 2; 2],
        };
        // Fit the patch grid to the 512px reference canvas. Diffusers rounds
        // both the scaled extent and the centered origin to nearest even.
        let side = (64 / p) as f64;
        let axis = |n: usize| {
            let span = (side * n as f64 / rows.max(columns) as f64).round_ties_even();
            let start = ((side - span) / 2.).round_ties_even();
            // Upstream linspace scales the absolute endpoint, including the offset.
            let last = n.saturating_sub(1);
            let end = (start + span) * last as f64 / n as f64;
            move |i: usize| start + i as f64 * (end - start) / last.max(1) as f64
        };
        let (y_coord, x_coord) = (axis(rows), axis(columns));
        let count = rows
            .checked_mul(columns)
            .ok_or_else(|| invalid("patch count overflow"))?;
        let attn = grid.continuous_attention(op, F, 10000., count, |i| {
            [x_coord(i % columns), y_coord(i / columns), 0., 0.]
        })?;
        let mut x = self.image.embed(op, sample)?;
        let mut skips = Vec::new();
        for (i, block) in self.blocks.iter().enumerate() {
            if let Some((norm, linear)) = &block.skip {
                let skip = skips.pop().ok_or_else(|| invalid("missing long skip"))?;
                let joined = concat(op, &x, &skip, 2)?;
                let joined = norm.forward(op, joined)?;
                x = linear.forward(op, joined)?;
            }
            let shift = block.shift.forward(op, cond.clone())?;
            let shift = unsqueeze(op, &shift, &[1])?;
            let norm = block.norms[0].forward(op, x.clone())?;
            let q = op.add(&norm, &shift)?;
            let y = attn.forward(op, &block.image.stream, &q, None)?;
            let y = block.image.output.forward(op, y)?;
            x = op.add(&x, &y)?;
            let q = block.norms[1].forward(op, x.clone())?;
            let y = block.text.forward(op, &attn, &q, &text)?;
            x = op.add(&x, &y)?;
            let norm = block.norms[2].forward(op, x.clone())?;
            let y = block.ff.forward(op, norm)?;
            x = op.add(&x, &y)?;
            if i + 1 < self.blocks.len() / 2 {
                skips.push(x.clone());
            }
        }
        if !skips.is_empty() {
            return Err(invalid("unused long skip"));
        }
        let [scale, shift] = modulate(op, &self.modulation, &cond, d)?;
        let x = affine(op, &x, &shift, &scale, 1e-6)?;
        let y = self.output.forward(op, x)?;
        let y = self
            .image
            .restore(op, y, self.output.output_width() / p / p)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
