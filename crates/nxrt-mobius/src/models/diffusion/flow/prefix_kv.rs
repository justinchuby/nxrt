//! Image queries with a fixed caption prefix in every key/value sequence.
use super::*;
use crate::{
    models::diffusion::{TimeFeatures, patch::PatchGrid},
    nn::{GatedMlp, Mlp},
};

pub struct PrefixKvBlock {
    pub modulation: Linear,
    pub image_qkv: Linear,
    pub image_norm: HeadNorm,
    pub text_kv: Linear,
    pub text_norm: RmsNorm,
    pub output: Linear,
    pub mlp: GatedMlp,
}

impl PrefixKvBlock {
    fn attend(
        &self,
        op: &mut OpBuilder<'_>,
        attention: &JointAttention,
        x: Value,
        text: &Value,
    ) -> Result<Value> {
        let [q, k, v] = attention.fused_projection(op, (&self.image_qkv, &self.image_norm, x))?;
        let q = attention.rotate(op, &q)?;
        let k = attention.rotate(op, &k)?;
        let kv = self.text_kv.forward(op, text.clone())?;
        let [tk, tv]: [Value; 2] = split_last(op, &kv, &[self.image_qkv.input_width(); 2])?
            .try_into()
            .map_err(|_| invalid("expected packed text KV"))?;
        let [k, v] = attention.prepend_kv(op, &self.text_norm, [tk, tv], [k, v])?;
        let y = attention.attend(op, &q, &k, &v, None)?;
        self.output.forward(op, y)
    }
}

pub struct PrefixKvFlow {
    pub grid: PatchGrid,
    pub axes: [usize; 2],
    pub heads: usize,
    pub base: f64,
    pub expand: Option<Linear>,
    pub text_tokens: usize,
    pub text: Linear,
    pub time: TimeEmbedding,
    pub time_scale: f32,
    pub resolution: Option<Mlp>,
    pub blocks: Vec<PrefixKvBlock>,
    pub final_modulation: Linear,
    pub output: Linear,
}
impl PrefixKvFlow {
    fn condition(&self, op: &mut OpBuilder<'_>, time: Value) -> Result<Value> {
        let t = op.onnx("Mul", &[(&time).into(), Input::F32(self.time_scale)], &[])?;
        let mut c = self.time.forward(op, t)?;
        if let Some(layer) = &self.resolution {
            // The resolution is identical across this fixed grid. Project it
            // once and broadcast the resulting vector to all batch rows.
            let bytes = self
                .grid
                .extent
                .into_iter()
                .flat_map(|n| (n as f32).to_le_bytes())
                .collect();
            let hw = op.constant(&nxrt_ir::TensorData::from_raw(F, vec![2], bytes))?;
            let features = TimeFeatures {
                width: 128,
                frequency_shift: 0.,
                cosine_first: true,
                max_period: self.time.features.max_period,
            }
            .forward(op, hw)?;
            let features = op.reshape_to(&features, &[1, 256])?;
            let offset = layer.forward(op, features)?;
            c = op.add(&c, &offset)?;
        }
        Activation::Silu.forward(op, c)
    }
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let b = self.grid.batch;
        let c = self.grid.channels;
        let p = self.grid.patch;
        let [h, w] = self.grid.extent;
        let d = self.text.output_width();
        if [b, c, p, h, w, self.text_tokens].contains(&0)
            || !h.is_multiple_of(p)
            || !w.is_multiple_of(p)
            || self.blocks.is_empty()
            || !self.time_scale.is_finite()
            || self.axes[0]
                .checked_add(self.axes[1])
                .and_then(|x| x.checked_mul(self.heads))
                != Some(d)
        {
            return Err(invalid("invalid prefix KV flow geometry"));
        }
        let rows = h / p;
        let columns = w / p;
        let images = rows
            .checked_mul(columns)
            .ok_or_else(|| invalid("image token count overflow"))?;
        let image = g.input(
            "hidden_states",
            F,
            vec![b.into(), c.into(), h.into(), w.into()],
        )?;
        let time = g.input("timestep", F, vec![b.into()])?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![
                b.into(),
                self.text_tokens.into(),
                self.text.input_width().into(),
            ],
        )?;
        let mask = g.input("attention_mask", F, vec![b.into(), self.text_tokens.into()])?;
        let op = &mut g.ops();
        let grid = JointGrid {
            batch: b,
            text: 0,
            rows,
            columns,
            heads: self.heads,
            axes: self.axes,
        };
        let mask = caption_visibility(op, &mask, images)?;
        let attention = grid
            .attention_at(op, F, self.base, images, |i| {
                [(i / columns) as i64, (i % columns) as i64, 0, 0]
            })?
            .with_mask(Some(mask));
        let mut x = self.grid.embed(op, image)?;
        if let Some(layer) = &self.expand {
            x = layer.forward(op, x)?;
        }
        let text = self.text.forward(op, text)?;
        let cond = self.condition(op, time)?;
        for block in &self.blocks {
            let [s1, a1, g1, s2, a2, g2] = modulate(op, &block.modulation, &cond, d)?;
            let y = affine(op, &x, &s1, &a1, 1e-6)?;
            let y = block.attend(op, &attention, y, &text)?;
            x = residual(op, &x, &g1, y)?;
            let y = affine(op, &x, &s2, &a2, 1e-6)?;
            let y = block.mlp.forward(op, y)?;
            x = residual(op, &x, &g2, y)?;
        }
        let [shift, scale] = modulate(op, &self.final_modulation, &cond, d)?;
        let x = affine(op, &x, &shift, &scale, 1e-6)?;
        let y = self.output.forward(op, x)?;
        let out = restore_chw(
            op,
            &y,
            [rows as i64, columns as i64],
            c as i64,
            [p as i64; 2],
        )?;
        g.output("noise_pred", &out)?;
        g.finish()
    }
}

impl JointAttention {
    pub(super) fn prepend_kv(
        &self,
        op: &mut OpBuilder<'_>,
        norm: &RmsNorm,
        [tk, tv]: [Value; 2],
        [k, v]: [Value; 2],
    ) -> Result<[Value; 2]> {
        let tk = op.reshape_to(&tk, &[0, 0, -1, self.width])?;
        let tk = norm.forward(op, tk)?;
        let tk = op.transpose(&tk, &[0, 2, 1, 3])?;
        let tv = self.prepare(op, tv, None, None)?;
        let mut join = |prefix: &Value, tail: &Value| {
            op.onnx(
                "Concat",
                &[prefix.into(), tail.into()],
                &[("axis", Attribute::Int(2))],
            )
        };
        let k = join(&tk, &k)?;
        let v = join(&tv, &v)?;
        Ok([k, v])
    }
}
