//! Joint text/video denoising with learned, head-specific rotary phases.
use super::*;
use crate::{
    builder::Parameter,
    models::diffusion::{patch::PatchGrid, unsqueeze},
    nn::{batch_row_indices, read_parameter, scatter_add, unit_rms_norm, zeros},
};
const EPS: f32 = 1e-6;

pub struct Pool {
    pub query: Linear,
    pub kv: Linear,
    pub output: Linear,
}
impl Pool {
    fn forward(&self, op: &mut OpBuilder<'_>, x: &Value, mask: &Value) -> Result<Value> {
        let d = self.query.input_width();
        if !d.is_multiple_of(8) {
            return Err(invalid("expected eight caption pool heads"));
        }
        let weights = mask_column(op, mask)?;
        let sum = op.onnx("ReduceSum", &[(&weights).into(), Input::Ints(&[1])], &[])?;
        let sum = op.onnx("Max", &[(&sum).into(), Input::F32(1.)], &[])?;
        let weights = op.onnx("Div", &[(&weights).into(), (&sum).into()], &[])?;
        let rows = op.mul(x, &weights)?;
        let mean = op.onnx("ReduceSum", &[(&rows).into(), Input::Ints(&[1])], &[])?;
        let rows = join(op, &mean, x)?;
        let q = self.query.forward(op, mean)?;
        let kv = self.kv.forward(op, rows)?;
        let [k, v] = split_last(op, &kv, &[d, d])?
            .try_into()
            .map_err(|_| invalid("expected caption KV"))?;
        let mask = op.onnx(
            "Pad",
            &[mask.into(), Input::Ints(&[0, 1, 0, 0]), Input::F32(1.)],
            &[],
        )?;
        let mask = op.cast(&mask, DataType::Bool)?;
        let pool = JointAttention::without_positions(8, d / 8).with_mask(Some(unsqueeze(
            op,
            &mask,
            &[1, 2],
        )?));
        let q = pool.prepare(op, q, None, None)?;
        let k = pool.prepare(op, k, None, None)?;
        let v = pool.prepare(op, v, None, None)?;
        let y = pool.attend(op, &q, &k, &v, None)?;
        let y = op.reshape_to(&y, &[0, -1])?;
        self.output.forward(op, y)
    }
}

pub struct Stream {
    pub modulation: Linear,
    pub projection: refined::Projection,
    pub up: Linear,
    pub down: Linear,
}
fn normalized(op: &mut OpBuilder<'_>, x: &Value, s: &Value) -> Result<Value> {
    let y = unit_rms_norm(op, x, EPS)?;
    scaled(op, &y, s)
}
fn update(op: &mut OpBuilder<'_>, x: &Value, g: &Value, y: Value) -> Result<Value> {
    let y = unit_rms_norm(op, &y, EPS)?;
    let g = op.unary("Tanh", g)?;
    residual(op, x, &g, y)
}
impl Stream {
    fn start(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        cond: &Value,
    ) -> Result<(Value, [Value; 3])> {
        let [s, g, a, b] = modulate(op, &self.modulation, cond, self.down.output_width())?;
        Ok((normalized(op, x, &s)?, [g, a, b]))
    }
    fn finish(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        y: Value,
        [g, a, b]: [Value; 3],
    ) -> Result<Value> {
        let y = self.projection.output.forward(op, y)?;
        let x = update(op, x, &g, y)?;
        let y = normalized(op, &x, &a)?;
        let y = self.up.forward(op, y)?;
        let y = FlowActivation::SwiGlu.apply(op, y, self.down.input_width())?;
        let y = self.down.forward(op, y)?;
        update(op, &x, &b, y)
    }
}
pub struct LastContext {
    pub modulation: Linear,
    pub key: Linear,
    pub value: Linear,
    pub norm: RmsNorm,
}
pub struct LearnedVideo {
    pub image: PatchGrid,
    pub frames: usize,
    pub tokens: usize,
    pub heads: usize,
    pub frequencies: Parameter,
    pub pool: Pool,
    pub time: TimeEmbedding,
    pub text: Linear,
    pub blocks: Vec<(Stream, Stream)>,
    pub last: (Stream, LastContext),
    pub final_modulation: Linear,
    pub output: Linear,
}
struct Phases {
    cos: Value,
    sin: Value,
    heads: i64,
    width: i64,
}
impl Phases {
    fn rotate(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        // Fold heads into the sequence so each head uses its own learned frequencies.
        let x = op.reshape_to(x, &[0, 1, -1, self.width])?;
        let x = Rotary::apply_phases(
            op,
            &x,
            &self.cos,
            &self.sin,
            1,
            self.width,
            RotaryLayout::AdjacentPairs,
        )?;
        op.reshape_to(&x, &[0, self.heads, -1, self.width])
    }
}
impl LearnedVideo {
    fn phases(&self, op: &mut OpBuilder<'_>, r: usize, c: usize, n: usize) -> Result<Phases> {
        let area = r * c;
        let scale = 192. / (area as f64).sqrt();
        op.check_inline_budget(fused::product(&[n, 12])?)?;
        let coord = |i: usize, size: usize| ((i as f64 + 0.5 - size as f64 / 2.) * scale) as f32;
        let data = (0..n)
            .flat_map(|i| [(i / area) as f32, coord(i / c % r, r), coord(i % c, c)])
            .flat_map(f32::to_le_bytes)
            .collect();
        let coords = op.constant(&nxrt_ir::TensorData::from_raw(F, vec![n, 3], data))?;
        let freq = read_parameter(op, &self.frequencies, F)?;
        let freq = op.reshape_to(&freq, &[3, -1])?;
        let theta = op.onnx("Gemm", &[(&coords).into(), (&freq).into()], &[])?;
        let heads = self.heads as i64;
        let width = (self.image.width / self.heads) as i64;
        let theta = op.reshape_to(&theta, &[n as i64, heads, width / 2])?;
        let theta = op.transpose(&theta, &[1, 0, 2])?;
        let theta = op.reshape_to(&theta, &[1, -1, width / 2])?;
        let mut table = |name: &str| -> Result<Value> {
            let x = op.unary(name, &theta)?;
            if self.image.batch == 1 {
                return Ok(x);
            }
            op.onnx(
                "Expand",
                &[
                    (&x).into(),
                    Input::Ints(&[self.image.batch as i64, heads * n as i64, width / 2]),
                ],
                &[],
            )
        };
        Ok(Phases {
            cos: table("Cos")?,
            sin: table("Sin")?,
            heads,
            width,
        })
    }
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let grid = &self.image;
        let [h, w] = grid.extent;
        let (b, f, p, t, d) = (grid.batch, self.frames, grid.patch, self.tokens, grid.width);
        if p == 0
            || !h.is_multiple_of(p)
            || !w.is_multiple_of(p)
            || self.heads == 0
            || !d.is_multiple_of(self.heads)
            || !(d / self.heads).is_multiple_of(2)
        {
            return Err(invalid("invalid learned video geometry"));
        }
        let (r, c) = (h / p, w / p);
        let n = fused::product(&[f, r, c])?;
        fused::product(&[b, n, d])?;
        fused::product(&[b, t, d])?;
        let x = g.input(
            "hidden_states",
            F,
            vec![b.into(), grid.channels.into(), f.into(), h.into(), w.into()],
        )?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), t.into(), self.text.input_width().into()],
        )?;
        let mask = g.input(
            "encoder_attention_mask",
            DataType::Bool,
            vec![b.into(), t.into()],
        )?;
        let time = g.input("timestep", F, vec![b.into()])?;
        let op = &mut g.ops();
        let mask = op.cast(&mask, F)?;
        let pool = self.pool.forward(op, &text, &mask)?;
        let time = self.time.forward(op, time)?;
        let cond = op.add(&time, &pool)?;
        let cond = Activation::Silu.forward(op, cond)?;
        let mut text = self.text.forward(op, text)?;
        let x = op.transpose(&x, &[0, 2, 1, 3, 4])?;
        let x = op.reshape_to(&x, &[-1, grid.channels as i64, h as i64, w as i64])?;
        let weights = grid.patch_projection(op, false)?;
        let x = grid.project_grid(op, &weights, x, r * c)?;
        let mut x = op.reshape_to(&x, &[b as i64, n as i64, d as i64])?;
        let phases = self.phases(op, r, c, n)?;
        let attn = JointAttention::without_positions(self.heads, d / self.heads)
            .with_mask(Some(caption_visibility(op, &mask, n)?));
        let project = |op: &mut OpBuilder<'_>, stream: &Stream, x: &Value| -> Result<_> {
            let (input, params) = stream.start(op, x, &cond)?;
            let [q, k, v] = attn.project(op, &stream.projection.stream, &input)?;
            Ok(([phases.rotate(op, &q)?, phases.rotate(op, &k)?, v], params))
        };
        if !self.blocks.is_empty() {
            // Diffusers packs visible caption outputs to the left before projection.
            // An exclusive scan keeps the row order even with holes or an empty mask.
            let ids = op.cast(&mask, DataType::Int64)?;
            let ids = op.onnx(
                "CumSum",
                &[(&ids).into(), Input::I64(1)],
                &[("exclusive", Attribute::Int(1))],
            )?;
            let ids = unsqueeze(op, &ids, &[1])?;
            let ids = batch_row_indices(op, &ids, b as i64, t as i64)?;
            let ids = op.reshape_to(&ids, &[-1, 1])?;
            let base = zeros(op, Input::Ints(&[(b * t) as i64, d as i64]), F)?;
            let visible = mask_column(op, &mask)?;
            for (video, caption) in &self.blocks {
                let (parts, params) = project(op, video, &x)?;
                let (input, cp) = caption.start(op, &text, &cond)?;
                let prefix = attn.project(op, &caption.projection.stream, &input)?;
                let y = attn.join_projected(op, Some(prefix), parts)?;
                let rows = slice(op, &y, t as i64, (t + n) as i64)?;
                x = video.finish(op, &x, rows, params)?;
                let rows = slice(op, &y, 0, t as i64)?;
                let rows = op.mul(&rows, &visible)?;
                let rows = op.reshape_to(&rows, &[-1, d as i64])?;
                let rows = scatter_add(op, &base, &ids, &rows)?;
                let rows = op.reshape_to(&rows, &[b as i64, t as i64, d as i64])?;
                text = caption.finish(op, &text, rows, cp)?;
            }
        }
        let (video, last) = &self.last;
        let ([q, k, v], params) = project(op, video, &x)?;
        let [s] = modulate(op, &last.modulation, &cond, self.text.output_width())?;
        let text = normalized(op, &text, &s)?;
        let tk = last.key.forward(op, text.clone())?;
        let tv = last.value.forward(op, text)?;
        let [k, v] = attn.prepend_kv(op, &last.norm, [tk, tv], [k, v])?;
        let y = attn.attend(op, &q, &k, &v, None)?;
        let x = video.finish(op, &x, y, params)?;
        let [s, a] = modulate(op, &self.final_modulation, &cond, d)?;
        let y = affine(op, &x, &a, &s, EPS)?;
        let y = self.output.forward(op, y)?;
        let y = op.reshape_to(&y, &[-1, (r * c) as i64, self.output.output_width() as i64])?;
        let channels = self.output.output_width() / (p * p);
        let y = grid.restore(op, y, channels)?;
        let y = op.reshape_to(
            &y,
            &[b as i64, f as i64, channels as i64, h as i64, w as i64],
        )?;
        let y = op.transpose(&y, &[0, 2, 1, 3, 4])?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}

fn mask_column(op: &mut OpBuilder<'_>, mask: &Value) -> Result<Value> {
    op.memo_value(mask, b"video.mask_column".to_vec(), |op| {
        unsqueeze(op, mask, &[2])
    })
}
