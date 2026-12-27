//! Joint image and text attention with one extra caption per layer.
use super::*;
use crate::{
    models::diffusion::patch::restore_patches,
    nn::{GatedMlp, Mlp, SplitRoutedMlp, zeros},
};
use refined::Projection;

pub struct Branch {
    pub attention: Projection,
    pub dense: GatedMlp,
}
pub struct Layer {
    pub modulation: Linear,
    pub image: Branch,
    pub routed: Option<SplitRoutedMlp>,
    pub caption: Linear,
    pub index: usize,
}
pub struct LayeredFlow {
    pub grid: JointGrid,
    pub patch: usize,
    pub slots: usize,
    pub image: Linear,
    pub pooled: Mlp,
    pub time: TimeEmbedding,
    pub text: Linear,
    pub layer_tokens: usize,
    pub layer_count: usize,
    pub double: Vec<(Layer, Branch)>,
    pub single: Vec<Layer>,
    pub final_modulation: Linear,
    pub output: Linear,
}
fn join(op: &mut OpBuilder<'_>, a: &Value, b: &Value) -> Result<Value> {
    op.onnx(
        "Concat",
        &[a.into(), b.into()],
        &[("axis", Attribute::Int(1))],
    )
}
impl Branch {
    fn update(
        &self,
        op: &mut OpBuilder<'_>,
        x: &Value,
        attention: Value,
        [gate, shift, scale, out]: [Value; 4],
        routed: Option<&SplitRoutedMlp>,
    ) -> Result<Value> {
        let y = self.attention.output.forward(op, attention)?;
        let x = residual(op, x, &gate, y)?;
        let y = affine(op, &x, &shift, &scale, 1e-6)?;
        let mut z = self.dense.forward(op, y.clone())?;
        if let Some(experts) = routed {
            let extra = experts.forward(op, y)?;
            z = op.add(&z, &extra)?;
        }
        residual(op, &x, &out, z)
    }
}
impl LayeredFlow {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let grid = self.grid;
        let (b, r, c, p) = (grid.batch, grid.rows, grid.columns, self.patch);
        let n = fused::product(&[r, c])?;
        let area = fused::product(&[p, p])?;
        let d = self.image.output_width();
        let slots = self.slots;
        let layers = self.double.iter().map(|(l, _)| l).chain(&self.single);
        let last = layers
            .clone()
            .next_back()
            .ok_or_else(|| invalid("missing caption projections"))?;
        let t = self.layer_tokens;
        if slots < n
            || layers.clone().any(|l| l.index >= self.layer_count)
            || t == 0
            || !self.image.input_width().is_multiple_of(area)
            || !self.output.output_width().is_multiple_of(area)
        {
            return Err(invalid("invalid image or caption geometry"));
        }
        let channels = self.image.input_width() / area;
        let h = fused::product(&[r, p])?;
        let w = fused::product(&[c, p])?;
        let seq = slots
            .checked_add(grid.text)
            .and_then(|v| v.checked_add(t.checked_mul(2)?))
            .ok_or_else(|| invalid("sequence length overflow"))?;
        let attn = grid.attention_at(&mut g.ops(), F, 10000., seq, |i| {
            if i < n {
                [0, (i / c) as i64, (i % c) as i64, 0]
            } else {
                [0; 4]
            }
        })?;
        let input = g.input(
            "hidden_states",
            F,
            vec![b.into(), channels.into(), h.into(), w.into()],
        )?;
        let text = g.input(
            "encoder_hidden_states_t5",
            F,
            vec![b.into(), grid.text.into(), self.text.input_width().into()],
        )?;
        let captions = g.input(
            "encoder_hidden_states_llama3",
            F,
            vec![
                self.layer_count.into(),
                b.into(),
                t.into(),
                last.caption.input_width().into(),
            ],
        )?;
        let time = g.input("timesteps", F, vec![b.into()])?;
        let pooled = g.input(
            "pooled_embeds",
            F,
            vec![b.into(), self.pooled.input_width().into()],
        )?;
        let op = &mut g.ops();
        let time = self.time.forward(op, time)?;
        let pooled = self.pooled.forward(op, pooled)?;
        let cond = op.add(&time, &pooled)?;
        let cond = Activation::Silu.forward(op, cond)?;
        let patches = op.reshape_to(&input, &[0, 0, r as i64, p as i64, c as i64, p as i64])?;
        let patches = op.transpose(&patches, &[0, 2, 4, 3, 5, 1])?;
        let mut patches = op.reshape_to(&patches, &[0, n as i64, -1])?;
        if slots > n {
            let pad = zeros(
                op,
                Input::Ints(&[
                    b as i64,
                    (slots - n) as i64,
                    self.image.input_width() as i64,
                ]),
                F,
            )?;
            patches = join(op, &patches, &pad)?;
        }
        let mut x = self.image.forward(op, patches)?;
        let text = self.text.forward(op, text)?;
        let captions = layers
            .map(|l| {
                let y = op.onnx(
                    "Gather",
                    &[(&captions).into(), Input::I64(l.index as i64)],
                    &[],
                )?;
                l.caption.forward(op, y)
            })
            .collect::<Result<Vec<_>>>()?;
        // The last projected Llama layer is both persistent and a per-block input.
        let mut context = join(
            op,
            &text,
            captions.last().ok_or_else(|| invalid("missing caption"))?,
        )?;
        let mut extras = captions.iter();
        // Padding zeroes normalized keys only. Values still participate in
        // softmax attention, so an additive attention mask is not equivalent.
        let mut key_mask = |len: usize| -> Result<Option<Value>> {
            if slots == n {
                return Ok(None);
            }
            let bytes = (0..len)
                .flat_map(|i| if (n..slots).contains(&i) { 0f32 } else { 1f32 }.to_le_bytes())
                .collect();
            Ok(Some(op.constant(&nxrt_ir::TensorData::from_raw(
                F,
                vec![len, 1],
                bytes,
            ))?))
        };
        let image_mask = key_mask(slots)?;
        let joint_mask = key_mask(seq)?;
        let project =
            |op: &mut OpBuilder<'_>, layer: &Layer, x: &Value, mask: &Option<Value>| -> Result<_> {
                let mut parts = attn.project(op, &layer.image.attention.stream, x)?;
                if let Some(mask) = mask {
                    parts[1] = op.mul(&parts[1], mask)?;
                }
                Ok(parts)
            };
        let slots = slots as i64;
        let persistent = (grid.text + t) as i64;
        for ((layer, branch), extra) in self.double.iter().zip(&mut extras) {
            let ctx = join(op, &context, extra)?;
            let [a, b, g1, s1, k1, o1, u, v, g2, s2, k2, o2] =
                modulate(op, &layer.modulation, &cond, d)?;
            let image = affine(op, &x, &a, &b, 1e-6)?;
            let text = affine(op, &ctx, &u, &v, 1e-6)?;
            let image = project(op, layer, &image, &image_mask)?;
            let text = attn.project(op, &branch.attention.stream, &text)?;
            let y = attn.join_projected(op, Some(image), text)?;
            let image = slice(op, &y, 0, slots)?;
            x = layer
                .image
                .update(op, &x, image, [g1, s1, k1, o1], layer.routed.as_ref())?;
            // Discard temporary caption rows before their token-local feed-forward.
            let text = slice(op, &y, slots, slots + persistent)?;
            context = branch.update(op, &context, text, [g2, s2, k2, o2], None)?;
        }
        if !self.single.is_empty() {
            x = join(op, &x, &context)?;
        }
        for (i, (layer, extra)) in self.single.iter().zip(extras).enumerate() {
            let [a, b, g1, s, k, o] = modulate(op, &layer.modulation, &cond, d)?;
            let seq = join(op, &x, extra)?;
            let seq = affine(op, &seq, &a, &b, 1e-6)?;
            let parts = project(op, layer, &seq, &joint_mask)?;
            let y = attn.attend_projected(op, parts)?;
            let end = if i + 1 == self.single.len() {
                n as i64
            } else {
                slots + persistent
            };
            let y = slice(op, &y, 0, end)?;
            if end != slots + persistent {
                x = slice(op, &x, 0, end)?;
            }
            x = layer
                .image
                .update(op, &x, y, [g1, s, k, o], layer.routed.as_ref())?;
        }
        if self.single.is_empty() && self.slots > n {
            x = slice(op, &x, 0, n as i64)?;
        }
        let [shift, scale] = modulate(op, &self.final_modulation, &cond, d)?;
        let y = affine(op, &x, &shift, &scale, 1e-6)?;
        let y = self.output.forward(op, y)?;
        let y = restore_patches(op, y, self.output.output_width() / area, [h, w], p)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
