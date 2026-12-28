//! Image-first patch prediction with length-dependent positions and shared modulation.
use super::*;
use crate::{
    models::diffusion::{
        patch::{PatchGrid, shifted_scale},
        unsqueeze,
    },
    nn::GatedMlp,
};

pub struct LengthBlock {
    pub norms: [RmsNorm; 2],
    pub attention: CaptionAttention,
    pub mlp: GatedMlp,
}

pub struct LengthConditionedFlow {
    pub grid: PatchGrid,
    pub text_tokens: usize,
    pub text: Option<Linear>,
    pub heads: usize,
    pub axes: [usize; 3],
    pub base: f32,
    pub time: TimeEmbedding,
    pub modulation: Linear,
    pub blocks: Vec<LengthBlock>,
    pub epsilon: f32,
    pub final_modulation: Linear,
    pub output: Linear,
}

// Each angle is repeated on adjacent channels, but rotate_half pairs
// opposite halves. Standard split-half RotaryEmbedding repeats the entire
// frequency bank instead, so the two halves would share the wrong angles.
fn rotate(
    op: &mut OpBuilder<'_>,
    x: &Value,
    [cos, sin]: &[Value; 2],
    width: usize,
) -> Result<Value> {
    let halves = split_last(op, x, &[width / 2; 2])?;
    let neg = op.unary("Neg", &halves[1])?;
    let other = op.onnx(
        "Concat",
        &[(&neg).into(), (&halves[0]).into()],
        &[("axis", Attribute::Int(3))],
    )?;
    let a = op.mul(x, cos)?;
    let b = op.mul(&other, sin)?;
    op.add(&a, &b)
}

impl LengthConditionedFlow {
    fn attention(
        &self,
        op: &mut OpBuilder<'_>,
        lengths: &Value,
        images: usize,
        columns: usize,
    ) -> Result<(JointAttention, [Value; 2])> {
        let b = self.grid.batch as i64;
        let width = self.grid.width / self.heads;
        let n = images
            .checked_add(self.text_tokens)
            .ok_or_else(|| invalid("sequence overflow"))?;
        let bytes = n
            .checked_mul(24)
            .and_then(|v| v.checked_add(width.checked_mul(24)?))
            .ok_or_else(|| invalid("rotary budget overflow"))?;
        op.check_inline_budget(bytes)?;
        // Image positions use the actual text length of each batch row.
        // Text starts at zero, with only its valid prefix visible to attention.
        let lengths = unsqueeze(op, lengths, &[1])?;
        let indices = (0..n)
            .map(|i| if i < images { -1 } else { (i - images) as i64 })
            .flat_map(i64::to_le_bytes)
            .collect();
        let indices = op.constant(&nxrt_ir::TensorData::from_raw(
            DataType::Int64,
            vec![n],
            indices,
        ))?;
        let visible = op.onnx("Less", &[(&indices).into(), (&lengths).into()], &[])?;
        let mask = unsqueeze(op, &visible, &[1, 2])?;
        let image = op.onnx("Less", &[(&indices).into(), Input::I64(0)], &[])?;
        let time = op.onnx(
            "Where",
            &[(&image).into(), (&lengths).into(), (&indices).into()],
            &[],
        )?;
        let time = unsqueeze(op, &time, &[2])?;
        let spatial = (0..n)
            .flat_map(|i| {
                if i < images {
                    [(i / columns) as i64, (i % columns) as i64]
                } else {
                    [0, 0]
                }
            })
            .flat_map(i64::to_le_bytes)
            .collect();
        let spatial = op.constant(&nxrt_ir::TensorData::from_raw(
            DataType::Int64,
            vec![1, n, 2],
            spatial,
        ))?;
        let spatial = op.onnx(
            "Expand",
            &[(&spatial).into(), Input::Ints(&[b, n as i64, 2])],
            &[],
        )?;
        let pos = op.onnx(
            "Concat",
            &[(&time).into(), (&spatial).into()],
            &[("axis", Attribute::Int(2))],
        )?;
        let mut axes = Vec::with_capacity(width / 2);
        let mut freq = Vec::with_capacity(width / 2);
        for (axis, dim) in self.axes.into_iter().enumerate() {
            for i in (0..dim).step_by(2) {
                axes.push(axis as i64);
                freq.push(self.base.powf(i as f32 / dim as f32).recip());
            }
        }
        let [cos, sin] = indexed_phases(op, &pos, &axes, freq.into_iter())?;
        let pairs: Vec<_> = (0..width).map(|i| (i / 2) as i64).collect();
        let mut repeat = |x: &Value| {
            let y = op.onnx(
                "Gather",
                &[x.into(), Input::Ints(&pairs)],
                &[("axis", Attribute::Int(2))],
            )?;
            unsqueeze(op, &y, &[1])
        };
        Ok((
            JointAttention::without_positions(self.heads, width).with_mask(Some(mask)),
            [repeat(&cos)?, repeat(&sin)?],
        ))
    }
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let p = self.grid.patch;
        let [h, w] = self.grid.extent;
        let b = self.grid.batch;
        let d = self.grid.width;
        if [h, w, b, d, p, self.heads, self.text_tokens].contains(&0)
            || !h.is_multiple_of(p)
            || !w.is_multiple_of(p)
            || self.blocks.is_empty()
            || !self.base.is_finite()
            || self.base <= 1.
            || self.axes.iter().any(|&v| v == 0 || !v.is_multiple_of(2))
            || self
                .axes
                .iter()
                .try_fold(0usize, |s, &v| s.checked_add(v))
                .and_then(|v| v.checked_mul(self.heads))
                != Some(d)
        {
            return Err(invalid("invalid length-conditioned patch or rotary layout"));
        }
        let images = (h / p)
            .checked_mul(w / p)
            .ok_or_else(|| invalid("patch count overflow"))?;
        let mut g = GraphBuilder::new(limits);
        let sample = g.input(
            "hidden_states",
            F,
            vec![b.into(), self.grid.channels.into(), h.into(), w.into()],
        )?;
        let text = g.input(
            "text_bth",
            F,
            vec![
                b.into(),
                self.text_tokens.into(),
                self.text.as_ref().map_or(d, Linear::input_width).into(),
            ],
        )?;
        let lens = g.input("text_lens", DataType::Int64, vec![b.into()])?;
        let time = g.input("timestep", F, vec![b.into()])?;
        let op = &mut g.ops();
        let (attention, phases) = self.attention(op, &lens, images, w / p)?;

        let sample = self.grid.embed(op, sample)?;
        let text = match &self.text {
            Some(layer) => layer.forward(op, text)?,
            None => text,
        };
        let mut x = op.onnx(
            "Concat",
            &[(&sample).into(), (&text).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let c = self.time.forward(op, time)?;
        let activated = Activation::Silu.forward(op, c.clone())?;
        let [s1, a1, g1, s2, a2, g2] = modulate(op, &self.modulation, &activated, d)?;
        for block in &self.blocks {
            let y = block.norms[0].forward(op, x.clone())?;
            let y = shifted_scale(op, &y, &s1, &a1)?;
            let [q, k, v] = attention.project(op, &block.attention.stream, &y)?;
            let q = rotate(op, &q, &phases, d / self.heads)?;
            let k = rotate(op, &k, &phases, d / self.heads)?;
            let y = attention.attend(op, &q, &k, &v, None)?;
            let y = block.attention.output.forward(op, y)?;
            x = residual(op, &x, &g1, y)?;
            let y = block.norms[1].forward(op, x.clone())?;
            let y = shifted_scale(op, &y, &s2, &a2)?;
            let y = block.mlp.forward(op, y)?;
            x = residual(op, &x, &g2, y)?;
        }
        let x = slice(op, &x, 0, images as i64)?;
        let [scale, shift] = modulate(op, &self.final_modulation, &c, d)?;
        let x = affine(op, &x, &shift, &scale, self.epsilon)?;
        let y = self.output.forward(op, x)?;
        let y = self
            .grid
            .restore(op, y, self.output.output_width() / p / p)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
