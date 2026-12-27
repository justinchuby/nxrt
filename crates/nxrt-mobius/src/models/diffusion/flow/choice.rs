//! Image queries with text KV, a dense feed-forward path and optional
//! expert-selected token updates.
use super::*;
use crate::{
    models::diffusion::unsqueeze,
    nn::{ExpertChoice, LayerNorm},
};

pub struct ChoiceBlock {
    pub modulation: Linear,
    pub context: Linear,
    pub text_key: Linear,
    pub text_value: Linear,
    pub text_norm: RmsNorm,
    pub attention: refined::Projection,
    pub up: Linear,
    pub down: Linear,
    pub routed: Option<ExpertChoice>,
}
pub struct ChoiceFlow {
    pub grid: JointGrid,
    pub image: Linear,
    pub text: RmsNorm,
    pub text_width: usize,
    pub time: TimeEmbedding,
    pub time_norm: RmsNorm,
    pub blocks: Vec<ChoiceBlock>,
    pub final_modulation: Linear,
    pub output: Linear,
}
fn scaled(op: &mut OpBuilder<'_>, x: &Value, s: &Value) -> Result<Value> {
    let s = op.onnx("Add", &[s.into(), Input::F32(1.)], &[])?;
    op.mul(x, &s)
}
fn gated(op: &mut OpBuilder<'_>, x: &Value, g: &Value, y: Value) -> Result<Value> {
    let g = op.onnx("Clip", &[g.into(), Input::F32(-2.), Input::F32(2.)], &[])?;
    let g = op.unary("Tanh", &g)?;
    residual(op, x, &g, y)
}
impl ChoiceFlow {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let mut g = GraphBuilder::new(limits);
        let grid = self.grid;
        let mut attn =
            grid.positioned_attention(&mut g.ops(), F, 10000., JointPositions::CenteredImage)?;
        let image_rotary = attn.suffix(&mut g.ops(), grid.text as i64)?;
        let n = grid.rows * grid.columns;
        let b = grid.batch;
        let d = self.image.output_width();
        let input = g.input(
            "hidden_states",
            F,
            vec![b.into(), n.into(), self.image.input_width().into()],
        )?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b.into(), grid.text.into(), self.text_width.into()],
        )?;
        let mask = g.input(
            "encoder_hidden_states_mask",
            F,
            vec![b.into(), grid.text.into()],
        )?;
        let time = g.input("timestep", F, vec![b.into()])?;
        let op = &mut g.ops();
        attn.mask = Some(caption_visibility(op, &mask, n)?);
        let text = self.text.forward(op, text)?;
        let mut x = self.image.forward(op, input)?;
        let time = op.onnx("Mul", &[(&time).into(), Input::F32(1000.)], &[])?;
        let time = self.time.forward(op, time)?;
        let time = self.time_norm.forward(op, time)?;
        let cond = Activation::Silu.forward(op, time.clone())?;
        let expanded = if self.blocks.iter().any(|layer| layer.routed.is_some()) {
            let time = unsqueeze(op, &time, &[1])?;
            Some(op.onnx(
                "Expand",
                &[(&time).into(), Input::Ints(&[b as i64, n as i64, d as i64])],
                &[],
            )?)
        } else {
            None
        };
        let norm = LayerNorm::without_affine(1e-6, F)?;
        for block in &self.blocks {
            let [a, g1, m, g2] = modulate(op, &block.modulation, &cond, d)?;
            let y = norm.forward(op, x.clone())?;
            let y = scaled(op, &y, &a)?;
            let [q, k, v] = attn.project(op, &block.attention.stream, &y)?;
            let context = block.context.forward(op, text.clone())?;
            let tk = block.text_key.forward(op, context.clone())?;
            let tv = block.text_value.forward(op, context)?;
            let [k, v] = attn.prepend_kv(op, &block.text_norm, [tk, tv], [k, v])?;
            let q = image_rotary.rotate(op, &q)?;
            let k = attn.rotate(op, &k)?;
            let y = attn.attend(op, &q, &k, &v, None)?;
            let y = block.attention.output.forward(op, y)?;
            x = gated(op, &x, &g1, y)?;
            let raw = norm.forward(op, x.clone())?;
            let input = scaled(op, &raw, &m)?;
            let up = block.up.forward(op, input.clone())?;
            let y = FlowActivation::SwiGlu.apply(op, up, block.down.input_width())?;
            let mut y = block.down.forward(op, y)?;
            if let (Some(experts), Some(time)) = (&block.routed, &expanded) {
                let router_input = op.onnx(
                    "Concat",
                    &[time.into(), (&raw).into()],
                    &[("axis", Attribute::Int(2))],
                )?;
                y = experts.add_to(op, router_input, &input, &y)?;
            }
            x = gated(op, &x, &g2, y)?;
        }
        let [scale, shift] = modulate(op, &self.final_modulation, &cond, d)?;
        let y = affine(op, &x, &shift, &scale, 1e-6)?;
        let y = self.output.forward(op, y)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
