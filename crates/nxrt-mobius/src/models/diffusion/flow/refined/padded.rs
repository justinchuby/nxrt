//! Image and caption refiners with learned, visible alignment tokens.
use super::*;

pub struct PaddedFlow {
    pub grid: JointGrid,
    pub patches: PatchGrid,
    pub base: f64,
    pub time: TimeEmbedding,
    pub time_scale: f32,
    pub caption_norm: RmsNorm,
    pub caption: Linear,
    pub image_pad: Parameter,
    pub caption_pad: Parameter,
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
        let image_len = padded(count)?;
        let text_len = padded(grid.text)?;
        let total = image_len
            .checked_add(text_len)
            .ok_or_else(|| invalid("joint length overflow"))?;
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
        let t = op.onnx("Mul", &[(&time).into(), Input::F32(self.time_scale)], &[])?;
        let t = self.time.forward(op, t)?;
        let t = unsqueeze(op, &t, &[1])?;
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
                          pad: &Parameter,
                          blocks: &[Refiner]|
         -> Result<Value> {
            if n < len {
                let token = read_parameter(op, pad, F)?;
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
                mask: None,
                heads: attn.heads,
                width: attn.width,
            };
            for block in blocks {
                x = block.forward(op, &local, x, &t, None, None)?;
            }
            Ok(x)
        };
        let image = refine(
            image,
            0,
            image_len,
            count,
            &self.image_pad,
            &self.image_layers,
        )?;
        let text = refine(
            text,
            image_len,
            text_len,
            grid.text,
            &self.caption_pad,
            &self.caption_layers,
        )?;
        let mut x = join(op, &image, &text)?;
        for block in &self.layers {
            x = block.forward(op, &attn, x, &t, None, None)?;
        }
        // The terminal projection is token-local. Skip the caption and padding.
        let x = slice(op, &x, 0, count as i64)?;
        let y = final_projection(op, x, t, &self.final_scale, &self.output)?;
        let y = self.patches.restore(op, y, c)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
