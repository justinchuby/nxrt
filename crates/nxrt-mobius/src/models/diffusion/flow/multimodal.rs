//! Joint image and caption blocks with a context-only final projection.
use super::super::patch::{PatchGrid, PatchPositions, shifted_scale};
use super::*;
use crate::nn::{LayerNorm, Mlp};

pub enum CaptionStream {
    Update(Box<DualStream>),
    Final {
        modulation: Linear,
        attention: AttentionStream,
    },
}
pub struct MultimodalBlock {
    pub image: DualStream,
    pub caption: CaptionStream,
    pub parallel: Option<(AttentionStream, Linear)>,
}
pub struct MultimodalFlow {
    pub grid: PatchGrid,
    pub heads: usize,
    pub text_tokens: usize,
    pub context: Linear,
    pub pooled_width: usize,
    pub pooled: Mlp,
    pub time: TimeEmbedding,
    pub blocks: Vec<MultimodalBlock>,
    pub final_modulation: Linear,
    pub output: Linear,
}

impl MultimodalFlow {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let grid = &self.grid;
        let [h, w] = grid.extent;
        let p = grid.patch;
        let d = grid.width;
        let b = grid.batch;
        let bad = || invalid("invalid joint image grid, width or block schedule");
        if [b, h, w, p, d, self.heads, self.text_tokens, grid.channels].contains(&0)
            || !d.is_multiple_of(self.heads)
            || !h.is_multiple_of(p)
            || !w.is_multiple_of(p)
            || !matches!(grid.positions, PatchPositions::Cropped { .. })
            || self.blocks.is_empty()
        {
            return Err(bad());
        }
        let area = p.checked_mul(p).ok_or_else(bad)?;
        let c = self.output.output_width() / area;
        if c == 0 || !self.output.output_width().is_multiple_of(area) {
            return Err(bad());
        }
        let count = (h / p).checked_mul(w / p).ok_or_else(bad)?;
        let seq = count.checked_add(self.text_tokens).ok_or_else(bad)?;
        for dims in [[b, h, w, c.max(grid.channels)], [b, seq, d, 1]] {
            dims.into_iter()
                .try_fold(4usize, usize::checked_mul)
                .filter(|&v| v <= isize::MAX as usize)
                .ok_or_else(bad)?;
        }
        let attention = JointAttention {
            phases: None,
            heads: self.heads,
            width: (d / self.heads) as i64,
        };
        let mut g = GraphBuilder::new(limits);
        let x = g.input(
            "sample",
            F,
            vec![b.into(), grid.channels.into(), h.into(), w.into()],
        )?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![
                b.into(),
                self.text_tokens.into(),
                self.context.input_width().into(),
            ],
        )?;
        let pool = g.input(
            "pooled_projections",
            F,
            vec![b.into(), self.pooled_width.into()],
        )?;
        let t = g.input("timestep", F, vec![b.into()])?;
        let op = &mut g.ops();
        let mut image = grid.embed(op, x)?;
        let mut text = self.context.forward(op, text)?;
        let time = self.time.forward(op, t)?;
        let pool = self.pooled.forward(op, pool)?;
        let cond = op.add(&time, &pool)?;
        let cond = Activation::Silu.forward(op, cond)?;
        let norm = LayerNorm::without_affine(1e-6, F)?;
        for (i, block) in self.blocks.iter().enumerate() {
            let (caption, context, update) = match &block.caption {
                CaptionStream::Update(stream) if i + 1 < self.blocks.len() => {
                    let t = modulate::<6>(op, &stream.modulation, &cond, d)?;
                    let y = affine(op, &text, &t[0], &t[1], 1e-6)?;
                    (&stream.attention, y, Some((stream, t)))
                }
                CaptionStream::Final {
                    modulation,
                    attention,
                } if i + 1 == self.blocks.len() => {
                    let [scale, shift] = modulate(op, modulation, &cond, d)?;
                    (attention, affine(op, &text, &shift, &scale, 1e-6)?, None)
                }
                _ => return Err(bad()),
            };
            let normalized = norm.forward(op, image.clone())?;
            let (params, extra) = if let Some((stream, output)) = &block.parallel {
                let [
                    shift,
                    scale,
                    gate,
                    ff_shift,
                    ff_scale,
                    ff_gate,
                    extra_shift,
                    extra_scale,
                    extra_gate,
                ] = modulate(op, &block.image.modulation, &cond, d)?;
                let y = shifted_scale(op, &normalized, &extra_shift, &extra_scale)?;
                let y = attention.forward(op, stream, &y, None)?;
                (
                    [shift, scale, gate, ff_shift, ff_scale, ff_gate],
                    Some((extra_gate, output.forward(op, y)?)),
                )
            } else {
                (modulate::<6>(op, &block.image.modulation, &cond, d)?, None)
            };
            let pixels = shifted_scale(op, &normalized, &params[0], &params[1])?;
            // Image rows precede caption rows for this joint sequence.
            let joint = attention.forward(
                op,
                caption,
                &context,
                Some((&block.image.attention, &pixels)),
            )?;
            let left = slice(op, &joint, 0, count as i64)?;
            image =
                block
                    .image
                    .finish(op, image, left, params, &FlowActivation::GeluTanh, extra)?;
            if let Some((stream, t)) = update {
                let right = slice(op, &joint, count as i64, i64::MAX)?;
                text = stream.finish(op, text, right, t, &FlowActivation::GeluTanh, None)?;
            }
        }
        let [scale, shift] = modulate(op, &self.final_modulation, &cond, d)?;
        let y = affine(op, &image, &shift, &scale, 1e-6)?;
        let y = self.output.forward(op, y)?;
        let y = grid.restore(op, y, c)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
