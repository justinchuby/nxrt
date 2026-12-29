//! Size-conditioned joint image and caption blocks.
use super::*;

pub enum ViewLayout {
    Additive { side: usize },
    Rotary { axes: [usize; 2], masked: bool },
}
pub struct ViewLayer {
    pub modulation: Linear,
    pub stream: AttentionStream,
    pub projection: Linear,
    pub ff: Mlp,
}
pub struct GlyphPrior {
    pub glyph: Mlp,
    pub table: Parameter,
    pub projection: Mlp,
}
pub enum ViewCondition {
    Caption(Box<Linear>),
    Glyph(Box<GlyphPrior>),
}
impl ViewCondition {
    fn width(&self) -> usize {
        match self {
            Self::Caption(m) => m.input_width(),
            Self::Glyph(m) => m.glyph.input_width(),
        }
    }
    fn prepare(&self, g: &mut GraphBuilder, b: usize, n: usize) -> Result<Option<Value>> {
        let Self::Glyph(prior) = self else {
            return Ok(None);
        };
        let ids = g.input("prior_token_id", DataType::Int64, vec![b.into(), n.into()])?;
        let drop = g.input("prior_token_drop", DataType::Bool, vec![b.into(), n.into()])?;
        let op = &mut g.ops();
        let rows = crate::nn::read_parameter_rows(op, &prior.table, &ids, F)?;
        let drop = unsqueeze(op, &drop, &[2])?;
        // Drop embeddings before the biased projection, including unconditional CFG.
        let rows = op.onnx(
            "Where",
            &[(&drop).into(), Input::F32(0.), (&rows).into()],
            &[],
        )?;
        prior.projection.forward(op, rows).map(Some)
    }
}
pub struct View {
    pub layout: ViewLayout,
    pub batch: usize,
    pub text_tokens: usize,
    pub extent: [usize; 2],
    pub patch: usize,
    pub heads: usize,
    pub sample: Linear,
    pub conditioning: ViewCondition,
    pub time: Mlp,
    pub condition: Mlp,
    pub condition_width: usize,
    pub layers: Vec<ViewLayer>,
    pub modulation: Linear,
    pub output: Linear,
}

impl View {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let [height, width] = self.extent;
        let (p, b, t, d) = (
            self.patch,
            self.batch,
            self.text_tokens,
            self.sample.output_width(),
        );
        let bad = || invalid("invalid joint image grid or embedding dimensions");
        let area = p.checked_mul(p).filter(|&n| n > 0).ok_or_else(bad)?;
        let c = self.sample.input_width() / area;
        let out = self.output.output_width() / area;
        if [
            b,
            t,
            height,
            width,
            c,
            out,
            d,
            self.heads,
            self.layers.len(),
        ]
        .contains(&0)
            || !height.is_multiple_of(p)
            || !width.is_multiple_of(p)
            || !d.is_multiple_of(self.heads)
            || !d.is_multiple_of(4)
            || !self.sample.input_width().is_multiple_of(area)
            || !self.output.output_width().is_multiple_of(area)
        {
            return Err(bad());
        }
        let (h, w) = (height / p, width / p);
        let n = h.checked_mul(w).ok_or_else(bad)?;
        let seq = t.checked_add(n).ok_or_else(bad)?;
        let max_width = [
            self.sample.input_width(),
            self.output.output_width(),
            self.conditioning.width(),
            d,
            self.condition_width,
        ]
        .into_iter()
        .max()
        .unwrap_or(d);
        [b, seq, max_width, 4]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .filter(|&v| v <= isize::MAX as usize)
            .ok_or_else(bad)?;
        let mut g = GraphBuilder::new(limits);
        let sample = g.input(
            "sample",
            F,
            vec![b.into(), c.into(), height.into(), width.into()],
        )?;
        let caption = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), t.into(), self.conditioning.width().into()],
        )?;
        let time = g.input("timestep", F, vec![b.into()])?;
        let prior = self.conditioning.prepare(&mut g, b, n)?;
        let keys = if prior.is_some() {
            &["crop_coords", "target_size"][..]
        } else {
            &["original_size", "crop_coords", "target_size"][..]
        };
        let sizes = keys
            .iter()
            .map(|key| g.input(key, F, vec![b.into(), 2usize.into()]))
            .collect::<Result<Vec<_>>>()?;
        let mask = matches!(self.layout, ViewLayout::Rotary { masked: true, .. })
            .then(|| g.input("attention_mask", F, vec![b.into(), t.into()]))
            .transpose()?;
        let op = &mut g.ops();
        let features = |width| TimeFeatures {
            width,
            frequency_shift: 0.,
            max_period: 10000.,
            cosine_first: true,
        };
        let time = features(self.time.input_width()).forward(op, time)?;
        let time = self.time.forward(op, time)?;
        let sizes = op.onnx(
            "Concat",
            &sizes.iter().map(Input::from).collect::<Vec<_>>(),
            &[("axis", Attribute::Int(1))],
        )?;
        let sizes = op.reshape_to(&sizes, &[-1])?;
        let sizes = features(self.condition_width).forward(op, sizes)?;
        let sizes = op.reshape_to(&sizes, &[b as i64, -1])?;
        let sizes = self.condition.forward(op, sizes)?;
        let time = op.add(&time, &sizes)?;
        let time = Activation::Silu.forward(op, time)?;
        let (r, s, p) = (h as i64, w as i64, p as i64);
        let x = op.reshape_to(&sample, &[0, c as i64, r, p, s, p])?;
        let x = op.transpose(&x, &[0, 2, 4, 1, 3, 5])?;
        let x = op.reshape_to(&x, &[0, n as i64, -1])?;
        let mut x = self.sample.forward(op, x)?;
        if let Some(prior) = prior {
            x = op.add(&x, &prior)?;
        }
        let mut text = match &self.conditioning {
            ViewCondition::Caption(m) => m.forward(op, caption)?,
            ViewCondition::Glyph(m) => m.glyph.forward(op, caption)?,
        };
        let head = d / self.heads;
        let attn = match self.layout {
            ViewLayout::Additive { side } => {
                if side < h.max(w) {
                    return Err(bad());
                }
                x = op.reshape_to(&x, &[0, r, s, d as i64])?;
                x = axis_banks(op, x, [d / 2, d / 2], [(2, w, 1.), (1, h, 1.)])?;
                x = op.reshape_to(&x, &[0, n as i64, d as i64])?;
                JointAttention::without_positions(self.heads, head)
            }
            ViewLayout::Rotary { axes: [a, z], .. } => {
                if a == 0
                    || z == 0
                    || h.checked_mul(a).is_none()
                    || w.checked_mul(z).is_none()
                    || !head.is_multiple_of(4)
                {
                    return Err(bad());
                }
                let grid = JointGrid {
                    batch: b,
                    text: t,
                    rows: h,
                    columns: w,
                    heads: self.heads,
                    axes: [head / 2, head / 2],
                };
                let attn = grid.continuous_attention(op, F, 10000., seq, |i| {
                    let j = i.saturating_sub(t);
                    [((j / w) * a / h) as f64, ((j % w) * z / w) as f64, 0., 0.]
                })?;
                // Diffusers supplies the positive outer product as a floating 0/1 bias.
                let mask = mask
                    .map(|m| -> Result<_> {
                        let m = op.onnx(
                            "Pad",
                            &[
                                (&m).into(),
                                Input::Ints(&[0, 0, 0, n as i64]),
                                Input::F32(1.),
                            ],
                            &[],
                        )?;
                        let a = unsqueeze(op, &m, &[1, 3])?;
                        let b = unsqueeze(op, &m, &[1, 2])?;
                        let prod = op.mul(&a, &b)?;
                        let pos = op.onnx("Greater", &[(&prod).into(), Input::F32(0.)], &[])?;
                        op.cast(&pos, F)
                    })
                    .transpose()?;
                attn.with_mask(mask)
            }
        };
        let rotary = matches!(self.layout, ViewLayout::Rotary { .. });
        for (index, layer) in self.layers.iter().enumerate() {
            // Preserve joint attention. The last projection and MLP consume
            // image rows only. Slot order varies with the source layout.
            if index + 1 == self.layers.len() {
                let slots = if rotary {
                    [0, 2, 4, 6, 8, 10, 1, 3]
                } else {
                    [0, 1, 2, 3, 4, 5, 6, 7]
                };
                let [shift, scale, gate, ff_shift, ff_scale, ff_gate, ts, ta] =
                    selected_modulation(op, &layer.modulation, &time, d, 12, slots)?;
                let a = affine(op, &x, &shift, &scale, 1e-5)?;
                let b = affine(op, &text, &ts, &ta, 1e-5)?;
                let y = join(op, &b, &a)?;
                let y = attn.split_half_attention(op, &layer.stream, &y)?;
                let y = super::super::super::flow::slice_axis(op, &y, t as i64, i64::MAX, 1)?;
                let y = layer.projection.forward(op, y)?;
                x = residual(op, &x, &gate, y)?;
                let a = affine(op, &x, &ff_shift, &ff_scale, 1e-5)?;
                let y = layer.ff.forward(op, a)?;
                x = residual(op, &x, &ff_gate, y)?;
                break;
            }
            let params: [Value; 12] = modulate(op, &layer.modulation, &time, d)?;
            // v3 groups by stream, v4 interleaves image/text per parameter.
            let param = |stream: usize, index: usize| {
                &params[if rotary {
                    2 * index + stream
                } else {
                    stream * 6 + index
                }]
            };
            for j in [0, 3] {
                let a = affine(op, &x, param(0, j), param(0, j + 1), 1e-5)?;
                let b = affine(op, &text, param(1, j), param(1, j + 1), 1e-5)?;
                let y = join(op, &b, &a)?;
                let y = if j == 0 {
                    let y = attn.split_half_attention(op, &layer.stream, &y)?;
                    layer.projection.forward(op, y)?
                } else {
                    layer.ff.forward(op, y)?
                };
                let [ty, y] = op
                    .onnx_multi(
                        "Split",
                        2,
                        &[(&y).into(), Input::Ints(&[t as i64, n as i64])],
                        &[("axis", Attribute::Int(1))],
                    )?
                    .try_into()
                    .map_err(|_| bad())?;
                x = residual(op, &x, param(0, j + 2), y)?;
                text = residual(op, &text, param(1, j + 2), ty)?;
            }
        }
        let [scale, shift] = modulate(op, &self.modulation, &time, d)?;
        let x = affine(op, &x, &shift, &scale, if rotary { 1e-5 } else { 1e-6 })?;
        let y = self.output.forward(op, x)?;
        let y = op.reshape_to(&y, &[0, r, s, out as i64, p, p])?;
        let y = op.transpose(&y, &[0, 3, 1, 4, 2, 5])?;
        let y = op.reshape_to(&y, &[0, out as i64, height as i64, width as i64])?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
