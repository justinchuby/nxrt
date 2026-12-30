//! Dual-time audio velocity prediction with strided patches and grouped heads.
use super::super::{
    TimeEmbedding,
    patch::{residual, table},
};
use super::*;
use crate::nn::{Activation, GatedMlp, RmsNorm};

pub struct TimeBranch {
    pub embedding: TimeEmbedding,
    pub modulation: Linear,
}
impl TimeBranch {
    fn forward(&self, op: &mut OpBuilder<'_>, t: &Value, d: i64) -> Result<(Value, Value)> {
        let t = op.onnx("Mul", &[t.into(), Input::F32(1000.)], &[])?;
        let emb = self.embedding.forward(op, t)?;
        let active = Activation::Silu.forward(op, emb.clone())?;
        let y = self.modulation.forward(op, active)?;
        Ok((emb, op.reshape_to(&y, &[0, 6, d])?))
    }
}

pub struct GroupedAttention {
    pub projection: PromptAttention,
    pub norms: [RmsNorm; 2],
}

struct AttentionLayout {
    heads: usize,
    kv_heads: usize,
    width: usize,
    rope: Rotary,
    cos: Value,
    sin: Value,
    window: usize,
}

impl AttentionLayout {
    fn new(
        op: &mut OpBuilder<'_>,
        pos: &Value,
        dtype: DataType,
        [heads, kv_heads, width]: [usize; 3],
        theta: f64,
        window: usize,
    ) -> Result<Self> {
        let rope = Rotary::new(width, theta, 1., RotaryLayout::SplitHalves, None, 1.)?;

        let (cos, sin) = rope.phases(op, pos)?;
        Ok(Self {
            heads,
            kv_heads,
            width,
            rope,
            cos: op.cast(&cos, dtype)?,
            sin: op.cast(&sin, dtype)?,
            window,
        })
    }

    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        layer: &GroupedAttention,
        x: Value,
        context: Option<&Value>,
        windowed: bool,
    ) -> Result<Value> {
        let p = &layer.projection;
        let memory = context.unwrap_or(&x);
        let normalize =
            |op: &mut OpBuilder<'_>, v: Value, heads: usize, norm: &RmsNorm| -> Result<Value> {
                let y = op.reshape_to(&v, &[0, 0, heads as i64, self.width as i64])?;
                let y = norm.forward(op, y)?;
                let y = op.reshape_to(&y, &[0, 0, (heads * self.width) as i64])?;
                if context.is_none() {
                    self.rope.rotate(op, &y, &self.cos, &self.sin, heads)
                } else {
                    Ok(y)
                }
            };
        let q = p.query.forward(op, x.clone())?;
        let k = p.key.forward(op, memory.clone())?;
        let v = p.value.forward(op, memory.clone())?;
        let q = normalize(op, q, self.heads, &layer.norms[0])?;
        let k = normalize(op, k, self.kv_heads, &layer.norms[1])?;
        let window = windowed.then_some([self.window; 2]);
        let y = attend(op, &q, &k, &v, self.heads, self.kv_heads, window)?;
        p.output.forward(op, y)
    }
}

pub struct DualTimeBlock {
    pub norms: [RmsNorm; 3],
    pub attention: GroupedAttention,
    pub cross: GroupedAttention,
    pub modulation: Parameter,
    pub mlp: GatedMlp,
    pub windowed: bool,
}

pub struct DualTimeAudio {
    pub channels: usize,
    pub context_channels: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub theta: f64,
    pub window: usize,
    pub patch: usize,
    pub encode: [Parameter; 2],
    pub decode: [Parameter; 2],
    pub times: [TimeBranch; 2],
    pub condition: Linear,
    pub blocks: Vec<DualTimeBlock>,
    pub norm: RmsNorm,
    pub modulation: Parameter,
}

fn project(
    op: &mut OpBuilder<'_>,
    name: &str,
    x: &Value,
    params: &[Parameter; 2],
    patch: i64,
) -> Result<Value> {
    let kernel = read_parameter(op, &params[0], F)?;
    let bias = read_parameter(op, &params[1], F)?;
    let x = op.transpose(x, &[0, 2, 1])?;
    let y = op.onnx(
        name,
        &[(&x).into(), (&kernel).into(), (&bias).into()],
        &[("strides", Attribute::Ints(vec![patch]))],
    )?;
    op.transpose(&y, &[0, 2, 1])
}

impl DualTimeAudio {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let d = self.condition.output_width();
        if [
            self.channels,
            self.context_channels,
            self.heads,
            self.kv_heads,
            self.head_dim,
            self.patch,
            self.blocks.len(),
        ]
        .contains(&0)
            || !self.heads.is_multiple_of(self.kv_heads)
            || !self.head_dim.is_multiple_of(2)
            || self.heads.checked_mul(self.head_dim) != Some(d)
        {
            return Err(invalid("invalid dual-time audio geometry"));
        }
        let p = i64::try_from(self.patch).map_err(|_| invalid("audio patch exceeds Int64"))?;
        let mut g = GraphBuilder::new(limits);
        let b = g.symbol("batch")?;
        let frames = g.symbol("frames")?;
        let tokens = g.symbol("tokens")?;
        let x = g.input("sample", F, vec![b, frames, self.channels.into()])?;
        let context = g.input(
            "context_latents",
            F,
            vec![b, frames, self.context_channels.into()],
        )?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b, tokens, self.condition.input_width().into()],
        )?;
        let t = g.input("timestep", F, vec![b])?;
        let r = g.input("timestep_r", F, vec![b])?;
        let op = &mut g.ops();
        let dt = op.onnx("Sub", &[(&t).into(), (&r).into()], &[])?;
        let (a, u) = self.times[0].forward(op, &t, d as i64)?;
        let (b, v) = self.times[1].forward(op, &dt, d as i64)?;
        let emb = op.add(&a, &b)?;
        let controls = op.add(&u, &v)?;
        let dtype = self.times[0].embedding.dtype;
        let text = op.cast(&text, dtype)?;
        let text = self.condition.forward(op, text)?;
        let x = concatenate(op, &context, &x, 2)?;
        let length = op.onnx(
            "Shape",
            &[(&x).into()],
            &[("start", Attribute::Int(1)), ("end", Attribute::Int(2))],
        )?;
        // ONNX integer Mod with a positive divisor gives the right pad, zero for aligned input.
        let neg = op.unary("Neg", &length)?;
        let pad = op.onnx("Mod", &[(&neg).into(), Input::I64(p)], &[])?;
        let pads = op.onnx(
            "Concat",
            &[Input::Ints(&[0]), (&pad).into()],
            &[("axis", Attribute::Int(0))],
        )?;
        let x = op.onnx(
            "Pad",
            &[
                (&x).into(),
                (&pads).into(),
                Input::F32(0.),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        let x = project(op, "Conv", &x, &self.encode, p)?;
        let mut x = op.cast(&x, dtype)?;
        let pos = positions(op, &x)?;
        let attention = AttentionLayout::new(
            op,
            &pos,
            dtype,
            [self.heads, self.kv_heads, self.head_dim],
            self.theta,
            self.window,
        )?;
        for layer in &self.blocks {
            let [shift, scale, gate, ff_shift, ff_scale, ff_gate] =
                table(op, &layer.modulation, &controls, d, false)?;
            let y = adaptive::normalized(op, &layer.norms[0], &x, &scale, &shift)?;
            let y = attention.forward(op, &layer.attention, y, None, layer.windowed)?;
            x = residual(op, &x, &gate, y)?;
            let y = layer.norms[1].forward(op, x.clone())?;
            let y = attention.forward(op, &layer.cross, y, Some(&text), false)?;
            x = op.add(&x, &y)?;
            let y = adaptive::normalized(op, &layer.norms[2], &x, &ff_scale, &ff_shift)?;
            let y = layer.mlp.forward(op, y)?;
            x = residual(op, &x, &ff_gate, y)?;
        }
        let emb = unsqueeze(op, &emb, &[1])?;
        let emb = op.cast(&emb, F)?;
        let x = op.cast(&x, F)?;
        let [shift, scale] = table(op, &self.modulation, &emb, d, false)?;
        let x = adaptive::normalized(op, &self.norm, &x, &scale, &shift)?;
        let x = project(op, "ConvTranspose", &x, &self.decode, p)?;
        let y = op.onnx(
            "Slice",
            &[
                (&x).into(),
                Input::Ints(&[0]),
                (&length).into(),
                Input::Ints(&[1]),
            ],
            &[],
        )?;
        g.output("velocity", &y)?;
        g.finish()
    }
}

mod condition;
pub use condition::{AudioConditions, ConditionBlock, ConditionTower};
