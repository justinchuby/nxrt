//! Image and caption refiners with learned alignment or masked text.
use super::*;

pub enum Alignment {
    Learned {
        image: Parameter,
        caption: Parameter,
    },
    MaskedCaption,
}
pub struct PaddedFlow {
    pub grid: JointGrid,
    pub patches: PatchGrid,
    pub base: f64,
    pub time: TimeEmbedding,
    pub time_scale: f32,
    pub silu_before_modulation: bool,
    pub caption_norm: RmsNorm,
    pub caption: Linear,
    pub alignment: Alignment,
    pub image_layers: Vec<Refiner>,
    pub caption_layers: Vec<Refiner>,
    pub layers: Vec<Refiner>,
    pub final_scale: Linear,
    pub output: Linear,
}

impl PaddedFlow {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let grid = self.grid;
        let b = grid.batch;
        let count = grid
            .rows
            .checked_mul(grid.columns)
            .ok_or_else(|| invalid("image grid overflow"))?;
        let padded = |n: usize| {
            n.checked_next_multiple_of(32)
                .filter(|&v| v != 0)
                .ok_or_else(|| invalid("invalid aligned sequence"))
        };
        let (image_len, text_len, image_pad, caption_pad, mask) = match &self.alignment {
            Alignment::Learned { image, caption } => (
                padded(count)?,
                padded(grid.text)?,
                Some(image),
                Some(caption),
                None,
            ),
            Alignment::MaskedCaption => (
                count,
                grid.text,
                None,
                None,
                Some(g.input(
                    "encoder_attention_mask",
                    F,
                    vec![b.into(), grid.text.into()],
                )?),
            ),
        };
        let total = image_len
            .checked_add(text_len)
            .ok_or_else(|| invalid("joint length overflow"))?;
        let (attn, caption_mask) = if let Some(mask) = mask {
            self.masked_attention(&mut g.ops(), mask, image_len, total)?
        } else {
            // Caption alignment tokens advance on the first axis. Image padding
            // stays at the origin. Image patches occupy the next plane.
            let attn = grid.attention_at(&mut g.ops(), F, self.base, total, |i| {
                if i >= image_len {
                    [(i - image_len + 1) as i64, 0, 0, 0]
                } else if i < count {
                    [
                        (text_len + 1) as i64,
                        (i / grid.columns) as i64,
                        (i % grid.columns) as i64,
                        0,
                    ]
                } else {
                    [0; 4]
                }
            })?;
            (attn, None)
        };
        let [h, w] = self.patches.extent;
        let c = self.patches.channels;
        let image = g.input("sample", F, vec![b.into(), c.into(), h.into(), w.into()])?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![
                b.into(),
                grid.text.into(),
                self.caption.input_width().into(),
            ],
        )?;
        let time = g.input("timestep", F, vec![b.into()])?;
        let op = &mut g.ops();
        let t = if self.time_scale == 1. {
            time
        } else {
            op.onnx("Mul", &[(&time).into(), Input::F32(self.time_scale)], &[])?
        };
        let t = self.time.forward(op, t)?;
        let t = unsqueeze(op, &t, &[1])?;
        let cond = Activation::Silu.forward(op, t.clone())?;
        let modulation = if self.silu_before_modulation {
            &cond
        } else {
            &t
        };
        let proj = self.patches.patch_projection(op, true)?;
        let image = self.patches.project_grid(op, &proj, image, count)?;
        let text = self.caption_norm.forward(op, text)?;
        let text = self.caption.forward(op, text)?;
        let [cos, sin] = attn
            .phases
            .as_ref()
            .ok_or_else(|| invalid("expected rotary phases"))?;
        let mut refine = |mut x: Value,
                          offset: usize,
                          len: usize,
                          n: usize,
                          pad: Option<&Parameter>,
                          mask: Option<Value>,
                          blocks: &[Refiner]|
         -> Result<Value> {
            if n < len {
                let token = read_parameter(
                    op,
                    pad.ok_or_else(|| invalid("missing alignment token"))?,
                    F,
                )?;
                let padding = op.onnx(
                    "Expand",
                    &[
                        (&token).into(),
                        Input::Ints(&[b as i64, (len - n) as i64, self.patches.width as i64]),
                    ],
                    &[],
                )?;
                x = join(op, &x, &padding)?;
            }
            let mut section = |v: &Value| slice(op, v, offset as i64, (offset + len) as i64);
            let local = JointAttention {
                phases: Some([section(cos)?, section(sin)?]),
                mask,
                heads: attn.heads,
                width: attn.width,
            };
            for block in blocks {
                x = block.forward(op, &local, x, modulation, None, None)?;
            }
            Ok(x)
        };
        let image = refine(
            image,
            0,
            image_len,
            count,
            image_pad,
            None,
            &self.image_layers,
        )?;
        let text = refine(
            text,
            image_len,
            text_len,
            grid.text,
            caption_pad,
            caption_mask,
            &self.caption_layers,
        )?;
        let mut x = join(op, &image, &text)?;
        for block in &self.layers {
            x = block.forward(op, &attn, x, modulation, None, None)?;
        }
        // The terminal projection is token-local. Skip the caption and padding.
        let x = slice(op, &x, 0, count as i64)?;
        let y = final_projection(op, x, cond, &self.final_scale, &self.output)?;
        let area = self
            .patches
            .patch
            .checked_pow(2)
            .filter(|&v| v > 0 && self.output.output_width().is_multiple_of(v))
            .ok_or_else(|| invalid("invalid output patch area"))?;
        let y = self
            .patches
            .restore(op, y, self.output.output_width() / area)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}

impl PaddedFlow {
    fn masked_attention(
        &self,
        op: &mut OpBuilder<'_>,
        mask: Value,
        image: usize,
        total: usize,
    ) -> Result<(JointAttention, Option<Value>)> {
        let grid = self.grid;
        // Subtract each prompt length from both modalities. Relative RoPE
        // phases stay identical while the image grid becomes batch-independent.
        let table = JointGrid { batch: 1, ..grid }.attention_at(op, F, self.base, total, |i| {
            if i < image {
                [0, (i / grid.columns) as i64, (i % grid.columns) as i64, 0]
            } else {
                [i as i64 - total as i64, 0, 0, 0]
            }
        })?;
        let [cos, sin] = table
            .phases
            .ok_or_else(|| invalid("missing joint phases"))?;
        let valid = op.cast(&mask, DataType::Bool)?;
        let lengths = op.onnx("ReduceSum", &[(&mask).into(), Input::Ints(&[1])], &[])?;
        let lengths = op.cast(&lengths, DataType::Int64)?;
        let positions = (total as i64..total as i64 + grid.text as i64).collect::<Vec<_>>();
        let offsets = op.onnx("Sub", &[Input::Ints(&positions), (&lengths).into()], &[])?;
        let ids = op.onnx(
            "Where",
            &[(&valid).into(), (&offsets).into(), Input::I64(0)],
            &[],
        )?;
        let mut phases = |bank: Value| -> Result<Value> {
            let raster = slice(op, &bank, 0, image as i64)?;
            let raster = if grid.batch == 1 {
                raster
            } else {
                op.onnx(
                    "Expand",
                    &[
                        (&raster).into(),
                        Input::Ints(&[grid.batch as i64, image as i64, table.width / 2]),
                    ],
                    &[],
                )?
            };
            let bank = op.reshape_to(&bank, &[total as i64, table.width / 2])?;
            let caption = op.onnx("Gather", &[(&bank).into(), (&ids).into()], &[])?;
            join(op, &raster, &caption)
        };
        let phases = Some([phases(cos)?, phases(sin)?]);
        let visible = op.onnx(
            "Expand",
            &[
                Input::Bool(true),
                Input::Ints(&[grid.batch as i64, image as i64]),
            ],
            &[],
        )?;
        let all = join(op, &visible, &valid)?;
        let mask = Some(unsqueeze(op, &all, &[1, 2])?);
        Ok((
            JointAttention {
                phases,
                mask,
                heads: grid.heads,
                width: table.width,
            },
            Some(unsqueeze(op, &valid, &[1, 2])?),
        ))
    }
}
