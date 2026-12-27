//! Joint image/video and prompt streams with a time-conditioned text refiner.
use super::*;
mod history;
use crate::{
    builder::Parameter,
    models::diffusion::patch::video::project,
    nn::{LayerNorm, read_parameter},
};
pub use history::{FrameHistory, HistoryAttention, PackedHistory};

pub struct RefinerBlock {
    pub norms: [LayerNorm; 2],
    pub attention: AttentionStream,
    pub output: Linear,
    pub gates: Linear,
    pub ff: [Linear; 2],
}
pub struct TokenRefiner {
    pub time: TimeEmbedding,
    pub pooled: [Linear; 2],
    pub input: Linear,
    pub blocks: Vec<RefinerBlock>,
}
fn mlp(op: &mut OpBuilder<'_>, layers: &[Linear; 2], x: Value, act: Activation) -> Result<Value> {
    let x = layers[0].forward(op, x)?;
    let x = act.forward(op, x)?;
    layers[1].forward(op, x)
}
impl TokenRefiner {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        text: Value,
        t: Value,
        heads: usize,
        d: usize,
    ) -> Result<Value> {
        let mean = op.onnx(
            "ReduceMean",
            &[(&text).into(), Input::Ints(&[1])],
            &[("keepdims", Attribute::Int(0))],
        )?;
        let pooled = mlp(op, &self.pooled, mean, Activation::Silu)?;
        let time = self.time.forward(op, t)?;
        let cond = op.add(&time, &pooled)?;
        let cond = Activation::Silu.forward(op, cond)?;
        let mut x = self.input.forward(op, text)?;
        let attention = JointAttention::without_positions(heads, d / heads);
        for block in &self.blocks {
            let [a, b] = modulate(op, &block.gates, &cond, d)?;
            let y = block.norms[0].forward(op, x.clone())?;
            let y = attention.forward(op, &block.attention, &y, None)?;
            let y = block.output.forward(op, y)?;
            x = residual(op, &x, &a, y)?;
            let y = block.norms[1].forward(op, x.clone())?;
            let y = mlp(op, &block.ff, y, Activation::Silu)?;
            x = residual(op, &x, &b, y)?;
        }
        Ok(x)
    }
}
pub struct TextProjection {
    pub tokens: usize,
    pub norm: LayerNorm,
    pub layers: [Linear; 3],
}
impl TextProjection {
    fn input(&self, g: &mut GraphBuilder, b: usize) -> Result<Value> {
        let x = g.input(
            "encoder_hidden_states_2",
            F,
            vec![
                b.into(),
                self.tokens.into(),
                self.layers[0].input_width().into(),
            ],
        )?;
        let op = &mut g.ops();
        let mut x = self.norm.forward(op, x)?;
        for layer in &self.layers[..2] {
            x = layer.forward(op, x)?;
            x = Activation::GeluErf.forward(op, x)?;
        }
        self.layers[2].forward(op, x)
    }
}
pub struct ExtraContext {
    pub types: Parameter,
    pub text: TextProjection,
    pub image_tokens: usize,
    pub image_norms: [LayerNorm; 2],
    pub image: [Linear; 2],
}
pub enum VideoContext {
    Text(Option<Box<TextProjection>>),
    Pooled([Linear; 2]),
    Multimodal(Box<ExtraContext>),
}
/// How a second time embedding contributes before any guidance embedding.
pub enum ReferenceTime {
    Sum(TimeEmbedding),
    Mean(TimeEmbedding),
}
pub struct JointVideo<const N: usize = 3> {
    pub grid: JointGrid<N>,
    pub frames: usize,
    pub patch: [usize; 3],
    pub channels: usize,
    pub out: usize,
    pub projection: [Parameter; 2],
    pub theta: f64,
    pub time: TimeEmbedding,
    pub guidance: Option<TimeEmbedding>,
    pub reference_time: Option<ReferenceTime>,
    pub refiner: TokenRefiner,
    pub context: VideoContext,
    pub history: Option<PackedHistory>,
    pub dual: Vec<DualBlock>,
    pub single: Vec<SingleBlock>,
    pub final_modulation: Linear,
    pub output: Linear,
}
impl ExtraContext {
    fn combine(
        &self,
        op: &mut OpBuilder<'_>,
        text: Value,
        extra: Value,
        image: Value,
        sequence: usize,
    ) -> Result<(Value, Value)> {
        // The upstream all-zero check spans the entire batch. Only video
        // outputs are observed, so masking keys suffices at every layer.
        let abs = op.onnx("Abs", &[(&image).into()], &[])?;
        let max = op.onnx("ReduceMax", &[(&abs).into()], &[])?;
        let present = op.onnx("Greater", &[(&max).into(), Input::F32(0.)], &[])?;
        let bias = op.onnx(
            "Where",
            &[
                (&present).into(),
                Input::F32(0.),
                Input::F32(f32::NEG_INFINITY),
            ],
            &[],
        )?;
        let bias = op.onnx(
            "Expand",
            &[
                (&bias).into(),
                Input::Ints(&[1, 1, 1, self.image_tokens as i64]),
            ],
            &[],
        )?;
        let mask = op.onnx(
            "Pad",
            &[
                (&bias).into(),
                Input::Ints(&[0, (sequence - self.image_tokens) as i64]),
                Input::F32(0.),
                Input::Ints(&[3]),
            ],
            &[],
        )?;
        let image = self.image_norms[0].forward(op, image)?;
        let image = mlp(op, &self.image, image, Activation::GeluErf)?;
        let image = self.image_norms[1].forward(op, image)?;
        let types = read_parameter(op, &self.types, F)?;
        let mut tag = |x: Value, i| {
            let row = op.onnx("Gather", &[(&types).into(), Input::I64(i)], &[])?;
            op.add(&x, &row)
        };
        let image = tag(image, 2)?;
        let extra = tag(extra, 1)?;
        let text = tag(text, 0)?;
        let text = op.onnx(
            "Concat",
            &[(&image).into(), (&extra).into(), (&text).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        Ok((text, mask))
    }
}
impl<const N: usize> JointVideo<N> {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let JointGrid {
            batch: b,
            text: n,
            rows: h,
            columns: w,
            heads,
            ..
        } = self.grid;
        let f = self.frames;
        let [pt, ph, pw] = self.patch;
        let bad = || invalid("invalid joint video grid");
        if [b, n, h, w, f, pt, ph, pw, heads].contains(&0)
            || !matches!(N, 2 | 3)
            || N == 2 && (f != 1 || pt != 1)
        {
            return Err(bad());
        }
        let d = self.output.input_width();
        let mut text_len = n;
        if let VideoContext::Multimodal(c) = &self.context {
            text_len = n
                .checked_add(c.text.tokens)
                .and_then(|v| v.checked_add(c.image_tokens))
                .ok_or_else(bad)?;
        }
        if let VideoContext::Text(Some(c)) = &self.context {
            text_len = n.checked_add(c.tokens).ok_or_else(bad)?;
        }
        let history_len = if let Some(pack) = &self.history {
            if !matches!(self.context, VideoContext::Pooled(_)) {
                return Err(bad());
            }
            text_len = text_len.checked_add(pack.image_tokens).ok_or_else(bad)?;
            pack.count(self)?
        } else {
            0
        };
        let seq = f
            .checked_mul(h)
            .and_then(|v| v.checked_mul(w))
            .and_then(|v| v.checked_add(text_len))
            .and_then(|v| v.checked_add(history_len))
            .ok_or_else(bad)?;
        if self.channels == 0
            || self.out == 0
            || heads.checked_mul(
                self.grid
                    .axes
                    .into_iter()
                    .try_fold(0usize, usize::checked_add)
                    .ok_or_else(bad)?,
            ) != Some(d)
        {
            return Err(bad());
        }
        for sizes in [
            &[b, seq, d][..],
            &[b, f, h, w, pt, ph, pw, self.channels.max(self.out)],
        ] {
            sizes
                .iter()
                .copied()
                .try_fold(1usize, usize::checked_mul)
                .filter(|&v| v <= isize::MAX as usize)
                .ok_or_else(bad)?;
        }
        let extent = [f * pt, h * ph, w * pw];
        let mut shape = vec![b.into(), self.channels.into()];
        for &v in &extent[3 - N..] {
            shape.push(v.into());
        }
        let sample = g.input("sample", F, shape)?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), n.into(), self.refiner.input.input_width().into()],
        )?;
        let t = g.input("timestep", F, vec![b.into()])?;
        let mut text = self
            .refiner
            .forward(&mut g.ops(), text, t.clone(), heads, d)?;
        let mut cond = self.time.forward(&mut g.ops(), t)?;
        if let Some(reference) = &self.reference_time {
            let (ReferenceTime::Sum(layer) | ReferenceTime::Mean(layer)) = reference;
            let r = g.input("timestep_r", F, vec![b.into()])?;
            let y = layer.forward(&mut g.ops(), r)?;
            cond = g.ops().add(&cond, &y)?;
            if matches!(reference, ReferenceTime::Mean(_)) {
                cond = g
                    .ops()
                    .onnx("Mul", &[(&cond).into(), Input::F32(0.5)], &[])?;
            }
        }
        if let Some(layer) = &self.guidance {
            let x = g.input("guidance", F, vec![b.into()])?;
            let y = layer.forward(&mut g.ops(), x)?;
            cond = g.ops().add(&cond, &y)?;
        }
        let mask = match &self.context {
            VideoContext::Text(projection) => {
                if let Some(layer) = projection {
                    let x = layer.input(&mut g, b)?;
                    text = g.ops().onnx(
                        "Concat",
                        &[(&x).into(), (&text).into()],
                        &[("axis", Attribute::Int(1))],
                    )?;
                }
                None
            }
            VideoContext::Pooled(layers) => {
                let x = g.input(
                    "pooled_projections",
                    F,
                    vec![b.into(), layers[0].input_width().into()],
                )?;
                let y = mlp(&mut g.ops(), layers, x, Activation::Silu)?;
                cond = g.ops().add(&cond, &y)?;
                None
            }
            VideoContext::Multimodal(c) => {
                let x = c.text.input(&mut g, b)?;
                let z = g.input(
                    "image_embeds",
                    F,
                    vec![
                        b.into(),
                        c.image_tokens.into(),
                        c.image[0].input_width().into(),
                    ],
                )?;
                let (y, mask) = c.combine(&mut g.ops(), text, x, z, seq)?;
                text = y;
                Some(mask)
            }
        };
        let history = self
            .history
            .as_ref()
            .map(|pack| pack.inputs(&mut g, self, &mut text))
            .transpose()?;
        let op = &mut g.ops();
        let cond = Activation::Silu.forward(op, cond)?;
        let params = [&self.projection[0], &self.projection[1]];
        let mut image = if N == 2 {
            project(op, sample, params, [ph, pw])?
        } else {
            project(op, sample, params, self.patch)?
        };
        // A joint permutation puts stationary text first, preserving all
        // attention pairs and letting both stages reuse the image flow blocks.
        let attention = if let (Some(pack), Some(mut parts)) = (&self.history, history) {
            parts.push(image);
            image = op.onnx(
                "Concat",
                &parts.iter().map(Input::from).collect::<Vec<_>>(),
                &[("axis", Attribute::Int(1))],
            )?;
            pack.frames
                .attention(op, self.grid, self.theta, seq, text_len)?
        } else {
            self.grid
                .attention_at(op, F, self.theta, seq, |i| {
                    let j = i.saturating_sub(text_len);
                    let row = (j / w % h) as i64;
                    let col = (j % w) as i64;
                    if N == 2 {
                        [row, col, 0, 0]
                    } else {
                        [(j / (h * w)) as i64, row, col, 0]
                    }
                })?
                .with_mask(mask)
        };
        let split = text_len as i64;
        let activation = FlowActivation::GeluTanh;
        for block in &self.dual {
            let a = modulate(op, &block.text.modulation, &cond, d)?;
            let b = modulate(op, &block.image.modulation, &cond, d)?;
            [text, image] =
                block.forward(op, &attention, [text, image], [a, b], split, &activation)?;
        }
        if !self.single.is_empty() {
            let mut x = op.onnx(
                "Concat",
                &[(&text).into(), (&image).into()],
                &[("axis", Attribute::Int(1))],
            )?;
            for block in &self.single {
                let params = modulate(op, &block.modulation, &cond, d)?;
                x = block.forward(op, &attention, x, params, &activation)?;
            }
            image = slice(op, &x, split, i64::MAX)?;
        }
        if history_len > 0 {
            image = slice(op, &image, history_len as i64, i64::MAX)?;
        }
        let [scale, shift] = modulate(op, &self.final_modulation, &cond, d)?;
        let y = affine(op, &image, &shift, &scale, 1e-6)?;
        let y = self.output.forward(op, y)?;
        // The projection stores channels before the intra-patch axes.
        let c = self.out as i64;
        let [pt, ph, pw] = self.patch.map(|x| x as i64);
        let [f, h, w] = [f, h, w].map(|x| x as i64);
        let y = if N == 2 {
            let y = op.reshape_to(&y, &[0, h, w, c, ph, pw])?;
            let y = op.transpose(&y, &[0, 3, 1, 4, 2, 5])?;
            op.reshape_to(&y, &[0, c, h * ph, w * pw])?
        } else {
            let y = op.reshape_to(&y, &[0, f, h, w, c, pt, ph, pw])?;
            let y = op.transpose(&y, &[0, 4, 1, 5, 2, 6, 3, 7])?;
            op.reshape_to(&y, &[0, c, f * pt, h * ph, w * pw])?
        };
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
