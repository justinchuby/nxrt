//! Causal token runs interleaved with bidirectional image spans.
use super::*;
use crate::{
    builder::Parameter,
    functional::embedding,
    models::diffusion::{TimeFeatures, patch::PatchGrid, phase_tables, unsqueeze},
    nn::{GatedMlp, Mlp},
};

pub struct InterleavedBlock {
    pub norms: [RmsNorm; 2],
    pub attention: CaptionAttention,
    pub mlp: GatedMlp,
}

pub struct InterleavedFlow {
    pub image: PatchGrid,
    pub references: Vec<(usize, PatchGrid)>,
    pub tokens: usize,
    pub embedding: Parameter,
    pub features: TimeFeatures,
    pub time_token: Mlp,
    pub condition: Mlp,
    pub heads: usize,
    pub base: f32,
    pub factors: Vec<f32>,
    pub amplitude: f32,
    pub blocks: Vec<InterleavedBlock>,
    pub norm: RmsNorm,
    pub modulation: Linear,
    pub output: Linear,
}

impl InterleavedFlow {
    fn attention(&self, op: &mut OpBuilder<'_>, length: usize) -> Result<JointAttention> {
        let width = self.image.width / self.heads;
        if width == 0
            || !width.is_multiple_of(2)
            || self.factors.len() != width / 2
            || !self.amplitude.is_finite()
            || self.amplitude <= 0.
            || !self.base.is_finite()
            || self.base <= 1.
            || self.factors.iter().any(|x| !x.is_finite() || *x <= 0.)
        {
            return Err(invalid("invalid scaled rotary configuration"));
        }
        let bytes = length
            .checked_mul(width)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| invalid("rotary phase table overflow"))?;
        op.check_inline_budget(bytes)?;
        let frequencies: Vec<_> = self
            .factors
            .iter()
            .enumerate()
            .map(|(i, f)| 1. / (f * self.base.powf((2 * i) as f32 / width as f32)))
            .collect();
        let mut cos = Vec::with_capacity(bytes / 2);
        let mut sin = Vec::with_capacity(bytes / 2);
        for i in 0..length {
            for &freq in &frequencies {
                let (s, c) = (i as f32 * freq).sin_cos();
                cos.extend((self.amplitude * c).to_le_bytes());
                sin.extend((self.amplitude * s).to_le_bytes());
            }
        }
        let phases = phase_tables(op, F, self.image.batch, length, width, [cos, sin])?;
        Ok(JointAttention {
            mask: None,
            phases: Some(phases),
            heads: self.heads,
            width: width as i64,
        })
    }

    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let b = self.image.batch;
        let d = self.image.width;
        if [b, d, self.heads, self.tokens].contains(&0)
            || !d.is_multiple_of(self.heads)
            || self.blocks.is_empty()
        {
            return Err(invalid("invalid interleaved flow geometry"));
        }
        let patches = |grid: &PatchGrid| {
            let [h, w] = grid.extent;
            let p = grid.patch;
            if [h, w, p].contains(&0)
                || !h.is_multiple_of(p)
                || !w.is_multiple_of(p)
                || grid.batch != b
                || grid.width != d
            {
                return Err(invalid("invalid interleaved image extent"));
            }
            (h / p)
                .checked_mul(w / p)
                .ok_or_else(|| invalid("patch count overflow"))
        };
        let append = |n: usize, k: usize| {
            n.checked_add(k)
                .filter(|&v| v <= i64::MAX as usize)
                .ok_or_else(|| invalid("interleaved length overflow"))
        };
        let mut spans = Vec::new();
        let mut offset = 0;
        let mut count = 0;
        for (end, grid) in &self.references {
            if *end < offset || *end > self.tokens {
                return Err(invalid("reference outside text sequence"));
            }
            if *end > offset {
                count = append(count, *end - offset)?;
                spans.push((count as i64, true));
            }
            count = append(count, patches(grid)?)?;
            spans.push((count as i64, false));
            offset = *end;
        }
        let split = append(append(count, self.tokens - offset)?, 1)?;
        spans.push((split as i64, true));
        let length = append(split, patches(&self.image)?)?;
        let attn = self.attention(&mut g.ops(), length)?;
        let ids = g.input(
            "input_ids",
            DataType::Int64,
            vec![b.into(), self.tokens.into()],
        )?;
        let t = g.input("timestep", F, vec![b.into()])?;
        let mut input = |name: &str, grid: &PatchGrid| {
            g.input(
                name,
                F,
                vec![
                    b.into(),
                    grid.channels.into(),
                    grid.extent[0].into(),
                    grid.extent[1].into(),
                ],
            )
        };
        let target = input("hidden_states", &self.image)?;
        let images = self
            .references
            .iter()
            .enumerate()
            .map(|(i, (_, grid))| input(&format!("reference_{i}"), grid))
            .collect::<Result<Vec<_>>>()?;
        let op = &mut g.ops();
        let bank = op.parameter(&self.embedding)?;
        let text = embedding(op, &bank, &ids)?;
        let text = op.cast(&text, F)?;
        let mut parts = Vec::new();
        let mut start = 0;
        for ((end, grid), image) in self.references.iter().zip(images) {
            if *end > start {
                parts.push(slice(op, &text, start as i64, *end as i64)?);
            }
            parts.push(grid.embed(op, image)?);
            start = *end;
        }
        if start == 0 {
            parts.push(text);
        } else if start < self.tokens {
            parts.push(slice(op, &text, start as i64, i64::MAX)?);
        }
        let features = self.features.forward(op, t)?;
        let time = self.time_token.forward(op, features.clone())?;
        parts.push(unsqueeze(op, &time, &[1])?);
        parts.push(self.image.embed(op, target)?);
        let inputs: Vec<_> = parts.iter().map(Input::Value).collect();
        let mut x = op.onnx("Concat", &inputs, &[("axis", Attribute::Int(1))])?;
        for block in &self.blocks {
            let norm = block.norms[0].forward(op, x.clone())?;
            let [q, k, v] = attn.project(op, &block.attention.stream, &norm)?;
            let q = attn.rotate_layout(op, &q, RotaryLayout::SplitHalves)?;
            let k = attn.rotate_layout(op, &k, RotaryLayout::SplitHalves)?;
            let y = attn.attend_spans(op, [q, k, v], &spans)?;
            let y = block.attention.output.forward(op, y)?;
            x = op.add(&x, &y)?;
            let norm = block.norms[1].forward(op, x.clone())?;
            let y = block.mlp.forward(op, norm)?;
            x = op.add(&x, &y)?;
        }
        let target = slice(op, &x, split as i64, i64::MAX)?;
        let target = self.norm.forward(op, target)?;
        let cond = self.condition.forward(op, features)?;
        let cond = Activation::Silu.forward(op, cond)?;
        let [shift, scale] = modulate(op, &self.modulation, &cond, d)?;
        let target = affine(op, &target, &shift, &scale, 1e-6)?;
        let y = self.output.forward(op, target)?;
        let y = self.image.restore(op, y, self.image.channels)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
