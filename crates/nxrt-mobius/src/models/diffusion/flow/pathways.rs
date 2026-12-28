//! Causal text prefix with full attention over generation tokens.
use super::*;
use crate::{
    builder::Parameter,
    models::diffusion::unsqueeze,
    nn::{GatedMlp, Mlp, read_parameter, read_parameter_rows, scatter_add, zeros},
};
use adaptive_video::ClipGrid;
use fused::product;
use refined::Projection;

pub enum FeedForward {
    Plain(Mlp),
    Gated(Box<GatedMlp>),
}
pub struct Pathway {
    pub input: RmsNorm,
    pub attention: Projection,
    pub post: RmsNorm,
    pub ff: FeedForward,
}
impl Pathway {
    fn finish(&self, op: &mut OpBuilder<'_>, x: &Value, y: Value) -> Result<Value> {
        let y = self.attention.output.forward(op, y)?;
        let x = op.add(x, &y)?;
        let y = self.post.forward(op, x.clone())?;
        let y = match &self.ff {
            FeedForward::Plain(m) => m.forward(op, y)?,
            FeedForward::Gated(m) => m.forward(op, y)?,
        };
        op.add(&x, &y)
    }
}
pub struct Layer {
    pub text: Pathway,
    pub generation: Pathway,
    pub prefix_norm: Option<RmsNorm>,
}
fn heads(op: &mut OpBuilder<'_>, a: &Value, b: &Value) -> Result<Value> {
    op.onnx(
        "Concat",
        &[a.into(), b.into()],
        &[("axis", Attribute::Int(2))],
    )
}
impl Layer {
    fn step(
        &self,
        op: &mut OpBuilder<'_>,
        [prefix, gen_pos]: [&JointAttention; 2],
        text: &Value,
        x: &Value,
        last: bool,
    ) -> Result<(Value, Value)> {
        let input = self.text.input.forward(op, text.clone())?;
        let stream = &self.text.attention.stream;
        let key = stream.key.forward(op, input.clone())?;
        let k = prefix.prepare(op, key, stream.norms.as_ref(), Some(1))?;
        let value = stream.value.forward(op, input.clone())?;
        let v = prefix.prepare(op, value, None, None)?;
        let rotate = |op: &mut OpBuilder<'_>, p: &JointAttention, x: &Value| {
            p.rotate_layout(op, x, RotaryLayout::SplitHalves)
        };
        let shared = if let Some(norm) = &self.prefix_norm {
            let y = norm.forward(op, k.clone())?;
            rotate(op, prefix, &y)?
        } else {
            rotate(op, prefix, &k)?
        };
        // Only prefix K/V reach the prediction in the terminal block.
        let text = if last {
            text.clone()
        } else {
            let query = stream.query.forward(op, input)?;
            let q = prefix.prepare(op, query, stream.norms.as_ref(), Some(0))?;
            let q = rotate(op, prefix, &q)?;
            let k = if self.prefix_norm.is_some() {
                rotate(op, prefix, &k)?
            } else {
                shared.clone()
            };
            let y = prefix.attend(op, &q, &k, &v, Some(true))?;
            self.text.finish(op, text, y)?
        };
        let y = self.generation.input.forward(op, x.clone())?;
        let [q, gk, gv] = gen_pos.project(op, &self.generation.attention.stream, &y)?;
        let q = rotate(op, gen_pos, &q)?;
        let gk = rotate(op, gen_pos, &gk)?;
        let k = heads(op, &shared, &gk)?;
        let v = heads(op, &v, &gv)?;
        let y = gen_pos.attend(op, &q, &k, &v, None)?;
        Ok((text, self.generation.finish(op, x, y)?))
    }
}

pub struct DomainProjection {
    pub bank: Parameter,
    pub bias: Parameter,
}
impl DomainProjection {
    fn project(&self, op: &mut OpBuilder<'_>, x: &Value, id: &Value) -> Result<Value> {
        let [domains, width] = self.bias.binding().logical_shape.as_slice() else {
            return Err(invalid("expected domain bias matrix"));
        };
        if *width == 0 || self.bank.binding().logical_shape.first() != Some(domains) {
            return Err(invalid("invalid domain projection shape"));
        }
        let width = *width as i64;
        let w = read_parameter_rows(op, &self.bank, id, F)?;
        let w = op.reshape_to(&w, &[-1, width])?;
        let bias = read_parameter_rows(op, &self.bias, id, F)?;
        op.onnx("Gemm", &[x.into(), (&w).into(), (&bias).into()], &[])
    }
}
pub struct Sound {
    pub tokens: usize,
    pub input: Linear,
    pub output: Linear,
    pub embedding: Parameter,
}
pub struct Action {
    pub tokens: usize,
    pub domain: usize,
    pub width: usize,
    pub input: DomainProjection,
    pub output: DomainProjection,
    pub embedding: Parameter,
}
pub struct PackedFlow {
    pub grid: ClipGrid,
    pub crop: [usize; 2],
    pub condition_frames: Vec<usize>,
    pub text_tokens: usize,
    pub embedding: Parameter,
    pub input: Linear,
    pub output: Linear,
    pub time: TimeEmbedding,
    pub scale: f32,
    pub heads: usize,
    pub head: usize,
    pub axes: [usize; 3],
    pub base: f64,
    pub layers: Vec<Layer>,
    pub norm: RmsNorm,
    pub sound: Option<Sound>,
    pub action: Option<Action>,
}
impl PackedFlow {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let [f, h, w] = self.grid.extent;
        let [height, width] = self.crop;
        let n = product(&self.grid.grid()?)?;
        let volume = product(&self.grid.patch)?;
        if self.grid.batch != 1
            || height > h
            || width > w
            || self.grid.patch[0] != 1
            || self.layers.is_empty()
            || !self.input.input_width().is_multiple_of(volume)
            || self.text_tokens == 0
            || !self.scale.is_finite()
        {
            return Err(invalid("invalid packed generation geometry"));
        }
        let c = self.input.input_width() / volume;
        let t = self.text_tokens;
        let audio = self.sound.as_ref().map_or(0, |a| a.tokens);
        let action = self.action.as_ref().map_or(0, |a| a.tokens);
        let total = [t, n, audio, action]
            .into_iter()
            .try_fold(0usize, usize::checked_add)
            .ok_or_else(|| invalid("packed sequence overflow"))?;
        product(&[total, self.input.output_width()])?;
        let ids = g.input("input_ids", DataType::Int64, vec![t.into()])?;
        let pos = g.input(
            "position_ids",
            DataType::Int64,
            vec![3usize.into(), total.into()],
        )?;
        let video = g.input(
            "vision_tokens",
            F,
            vec![
                1usize.into(),
                c.into(),
                f.into(),
                height.into(),
                width.into(),
            ],
        )?;
        let mut fixed = std::collections::BTreeSet::new();
        for &i in &self.condition_frames {
            if i >= f || !fixed.insert(i) {
                return Err(invalid("invalid or repeated condition frame"));
            }
        }
        let noisy = f - fixed.len();
        if noisy == 0 {
            return Err(invalid("expected at least one noisy frame"));
        }
        let patches = n / f;
        let predicted = noisy * patches;
        let time = g.input("timesteps", F, vec![(predicted + audio + action).into()])?;
        let sound = self
            .sound
            .as_ref()
            .map(|a| {
                g.input(
                    "sound_tokens",
                    F,
                    vec![a.input.input_width().into(), audio.into()],
                )
            })
            .transpose()?;
        let actions = self
            .action
            .as_ref()
            .map(|a| g.input("action_tokens", F, vec![action.into(), a.width.into()]))
            .transpose()?;
        let op = &mut g.ops();
        let pos = unsqueeze(op, &pos, &[1])?;
        let rotary = Rotary::interleaved(self.head, self.base, self.axes)?;
        let (cos, sin) = rotary.phases(op, &pos)?;
        let mut positions = |start, end| -> Result<_> {
            Ok(JointAttention {
                heads: self.heads,
                width: self.head as i64,
                phases: Some([slice(op, &cos, start, end)?, slice(op, &sin, start, end)?]),
                mask: None,
            })
        };
        let prefix = positions(0, t as i64)?;
        let gen_pos = positions(t as i64, total as i64)?;
        let mut text = read_parameter_rows(op, &self.embedding, &ids, F)?;
        text = unsqueeze(op, &text, &[0])?;
        let video = if [height, width] != [h, w] {
            op.onnx(
                "Pad",
                &[
                    (&video).into(),
                    Input::Ints(&[
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        (h - height) as i64,
                        (w - width) as i64,
                    ]),
                ],
                &[],
            )?
        } else {
            video
        };
        let video = self.grid.pack(op, &video, true)?;
        let mut x = self.input.forward(op, video)?;
        let time = op.onnx("Mul", &[(&time).into(), Input::F32(self.scale)], &[])?;
        let time = self.time.forward(op, time)?;
        // Scatter frame rows only. The spatial and channel axes stay intact.
        let selection = if fixed.is_empty() {
            None
        } else {
            op.check_inline_budget(product(&[noisy, 8])?)?;
            let bytes = (0..f)
                .filter(|i| !fixed.contains(i))
                .flat_map(|i| (i as i64).to_le_bytes())
                .collect();
            let ids = op.constant(&nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![noisy, 1],
                bytes,
            ))?;
            let vision_time = slice_axis(op, &time, 0, predicted as i64, 0)?;
            let vision_time = op.reshape_to(&vision_time, &[noisy as i64, patches as i64, -1])?;
            let rows = op.reshape_to(&x, &[f as i64, patches as i64, -1])?;
            let rows = scatter_add(op, &rows, &ids, &vision_time)?;
            x = op.reshape_to(&rows, &[1, n as i64, -1])?;
            Some(ids)
        };
        // Attach the small optional spans in a single concat so the
        // video activation is copied at most once when packing modalities.
        let mut spans = Vec::new();
        let append =
            |op: &mut OpBuilder<'_>, y: Value, start: usize, len: usize| -> Result<Value> {
                let y = if selection.is_some() {
                    let delta = slice_axis(op, &time, start as i64, (start + len) as i64, 0)?;
                    op.add(&y, &delta)?
                } else {
                    y
                };
                unsqueeze(op, &y, &[0])
            };
        if let (Some(a), Some(y)) = (&self.sound, sound) {
            let y = op.transpose(&y, &[1, 0])?;
            let y = a.input.forward(op, y)?;
            let emb = read_parameter(op, &a.embedding, F)?;
            let y = op.add(&y, &emb)?;
            spans.push(append(op, y, predicted, audio)?);
        }
        let mut domain = None;
        if let (Some(a), Some(y)) = (&self.action, actions) {
            let id = op.constant(&nxrt_ir::TensorData::from_raw(
                DataType::Int64,
                vec![1],
                (a.domain as i64).to_le_bytes().to_vec(),
            ))?;
            let y = a.input.project(op, &y, &id)?;
            let emb = read_parameter(op, &a.embedding, F)?;
            let y = op.add(&y, &emb)?;
            spans.push(append(op, y, predicted + audio, action)?);
            domain = Some(id);
        }
        if !spans.is_empty() {
            let inputs = std::iter::once(&x)
                .chain(&spans)
                .map(Input::from)
                .collect::<Vec<_>>();
            x = op.onnx("Concat", &inputs, &[("axis", Attribute::Int(1))])?;
        }
        if selection.is_none() {
            x = op.add(&x, &time)?;
        }
        for (i, layer) in self.layers.iter().enumerate() {
            (text, x) = layer.step(
                op,
                [&prefix, &gen_pos],
                &text,
                &x,
                i + 1 == self.layers.len(),
            )?;
        }
        let x = self.norm.forward(op, x)?;
        let video = slice(op, &x, 0, n as i64)?;
        let video = if let Some(ids) = selection {
            let rows = op.reshape_to(&video, &[f as i64, patches as i64, -1])?;
            let selected = op.onnx("GatherND", &[(&rows).into(), (&ids).into()], &[])?;
            let y = self.output.forward(op, selected)?;
            let base = zeros(
                op,
                Input::Ints(&[f as i64, patches as i64, self.output.output_width() as i64]),
                F,
            )?;
            let y = scatter_add(op, &base, &ids, &y)?;
            op.reshape_to(&y, &[1, n as i64, -1])?
        } else {
            self.output.forward(op, video)?
        };
        let mut video = self.grid.restore(op, &video)?;
        if [height, width] != [h, w] {
            video = op.onnx(
                "Slice",
                &[
                    (&video).into(),
                    Input::Ints(&[0, 0]),
                    Input::Ints(&[height as i64, width as i64]),
                    Input::Ints(&[3, 4]),
                ],
                &[],
            )?;
        }
        let sound = if let Some(a) = &self.sound {
            let y = slice(op, &x, n as i64, (n + audio) as i64)?;
            let y = a.output.forward(op, y)?;
            let y = op.reshape_to(&y, &[audio as i64, -1])?;
            Some(op.transpose(&y, &[1, 0])?)
        } else {
            None
        };
        let actions = if let (Some(a), Some(id)) = (&self.action, domain) {
            let y = slice(op, &x, (n + audio) as i64, (total - t) as i64)?;
            let y = op.reshape_to(&y, &[action as i64, -1])?;
            Some(a.output.project(op, &y, &id)?)
        } else {
            None
        };
        g.output("noise_pred", &video)?;
        if let Some(y) = sound {
            g.output("audio_noise_pred", &y)?;
        }
        if let Some(y) = actions {
            g.output("action_noise_pred", &y)?;
        }
        g.finish()
    }
}
