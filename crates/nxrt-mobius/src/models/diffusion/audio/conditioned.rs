//! Masked latent and text streams with local or shared adaptive normalization.
use super::super::{
    TimeEmbedding,
    patch::{affine, modulate, residual},
};
use super::*;
use crate::{
    models::convnext::global_response,
    nn::{Activation, RmsNorm, split_last},
};

pub struct TextConv {
    pub kernel: Parameter,
    pub bias: Parameter,
    pub norm: LayerNorm,
    pub expand: Linear,
    pub contract: Linear,
    pub response: [Parameter; 2],
}
impl Module for TextConv {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let w = read_parameter(op, &self.kernel, F)?;
        let b = read_parameter(op, &self.bias, F)?;
        let y = op.transpose(&x, &[0, 2, 1])?;
        let y = op.onnx(
            "Conv",
            &[(&y).into(), (&w).into(), (&b).into()],
            &[
                ("group", Attribute::Int(self.expand.input_width() as i64)),
                ("pads", Attribute::Ints(vec![3, 3])),
            ],
        )?;
        let y = op.transpose(&y, &[0, 2, 1])?;
        let y = self.norm.forward(op, y)?;
        let y = self.expand.forward(op, y)?;
        let y = Activation::Silu.forward(op, y)?;
        let scale = read_parameter(op, &self.response[0], F)?;
        let bias = read_parameter(op, &self.response[1], F)?;
        let y = global_response(op, y, scale, bias, &[1])?;
        let y = self.contract.forward(op, y)?;
        op.add(&x, &y)
    }
}

struct Stream {
    valid: Value,
    visible: Value,
    cos: Value,
    sin: Value,
}
impl Stream {
    fn new(op: &mut OpBuilder<'_>, mask: Value, x: &Value, rope: &Rotary) -> Result<Self> {
        let mask = op.cast(&mask, DataType::Bool)?;
        let visible = unsqueeze(op, &mask, &[1, 2])?;
        let valid = unsqueeze(op, &mask, &[2])?;
        let pos = positions(op, x)?;
        let (cos, sin) = rope.phases(op, &pos)?;
        Ok(Self {
            valid,
            visible,
            cos,
            sin,
        })
    }
    fn mask(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        op.onnx(
            "Where",
            &[(&self.valid).into(), (&x).into(), Input::F32(0.)],
            &[],
        )
    }
    fn embed(&self, op: &mut OpBuilder<'_>, mlp: &Mlp, x: Value) -> Result<Value> {
        let x = self.mask(op, x)?;
        let x = mlp.forward(op, x)?;
        self.mask(op, x)
    }
    fn mean(&self, op: &mut OpBuilder<'_>, text: &Value) -> Result<Value> {
        let mask = op.cast(&self.valid, F)?;
        let sum = |op: &mut OpBuilder<'_>, v: &Value| {
            op.onnx(
                "ReduceSum",
                &[v.into(), Input::Ints(&[1])],
                &[("keepdims", Attribute::Int(0))],
            )
        };
        let n = sum(op, &mask)?;
        let n = op.onnx("Max", &[(&n).into(), Input::F32(1.)], &[])?;
        let total = sum(op, text)?;
        op.div(&total, &n)
    }
}
pub struct StreamAttention {
    pub projection: PromptAttention,
    pub norms: Option<[RmsNorm; 2]>,
}
struct Layout {
    heads: usize,
    rope: Rotary,
    audio: Stream,
    text: Stream,
}
impl Layout {
    fn apply(
        &self,
        op: &mut OpBuilder<'_>,
        layer: &StreamAttention,
        x: Value,
        context: Option<Value>,
    ) -> Result<Value> {
        let memory = if context.is_some() {
            &self.text
        } else {
            &self.audio
        };
        let p = &layer.projection;
        let source = context.unwrap_or_else(|| x.clone());
        let mut q = p.query.forward(op, x)?;
        let mut k = p.key.forward(op, source.clone())?;
        let v = p.value.forward(op, source)?;
        // These norms span all heads before the split.
        if let Some([qn, kn]) = &layer.norms {
            q = qn.forward(op, q)?;
            k = kn.forward(op, k)?;
        }
        let q = self
            .rope
            .rotate(op, &q, &self.audio.cos, &self.audio.sin, self.heads)?;
        let k = self
            .rope
            .rotate(op, &k, &memory.cos, &memory.sin, self.heads)?;
        let y = crate::functional::sdpa(
            op,
            &q,
            &k,
            &v,
            SdpaOptions {
                layout: SdpaLayout::Packed {
                    query_heads: self.heads as i64,
                    kv_heads: self.heads as i64,
                },
                mask: Some(&memory.visible),
                scale: None,
                right_aligned_causal: None,
            },
        )?;
        let y = self.audio.mask(op, y)?;
        p.output.forward(op, y)
    }
}

pub enum Modulation {
    Local(Linear),
    Shared(Parameter),
}
pub struct ConditionedBlock {
    pub modulation: Modulation,
    pub attention: StreamAttention,
    pub cross: StreamAttention,
    pub cross_norm: Option<[LayerNorm; 2]>,
    pub ff: Mlp,
}

pub struct ConditionedAudio {
    pub channels: usize,
    pub text_width: usize,
    pub heads: usize,
    pub epsilon: f32,
    pub time: TimeEmbedding,
    pub input: Mlp,
    pub text: Mlp,
    pub convolutions: Vec<TextConv>,
    pub latent: Option<[Mlp; 2]>,
    pub global: Option<Linear>,
    pub use_text: bool,
    pub long_skip: bool,
    pub blocks: Vec<ConditionedBlock>,
    pub final_modulation: Linear,
    pub output: Linear,
}
impl ConditionedAudio {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let d = self.output.input_width();
        if self.heads == 0 || !d.is_multiple_of(self.heads) || self.blocks.is_empty() {
            return Err(invalid("invalid conditioned audio dimensions"));
        }
        let mut g = GraphBuilder::new(limits);
        let b = g.symbol("batch")?;
        let f = g.symbol("frames")?;
        let s = g.symbol("tokens")?;
        let sample = g.input("sample", F, vec![b, f, self.channels.into()])?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b, s, self.text_width.into()],
        )?;
        let mask = g.input("attention_mask", F, vec![b, f])?;
        let prompt = g.input("encoder_attention_mask", F, vec![b, s])?;
        let t = g.input("timestep", F, vec![b])?;
        let latent = self
            .latent
            .as_ref()
            .map(|pair| {
                g.input("latent_cond", F, vec![b, f, self.channels.into()])
                    .map(|v| (pair, v))
            })
            .transpose()?;
        let op = &mut g.ops();
        let rope = Rotary::new(
            d / self.heads,
            100000.,
            1.,
            RotaryLayout::SplitHalves,
            None,
            1.,
        )?;
        let audio = Stream::new(op, mask, &sample, &rope)?;
        let tokens = Stream::new(op, prompt, &text, &rope)?;
        let mut text = tokens.embed(op, &self.text, text)?;
        for conv in &self.convolutions {
            text = conv.forward(op, text)?;
        }
        if !self.convolutions.is_empty() {
            text = tokens.mask(op, text)?;
        }
        let mut x = audio.embed(op, &self.input, sample)?;
        if let Some(([embed, combine], z)) = latent {
            let z = audio.embed(op, embed, z)?;
            let y = concatenate(op, &x, &z, -1)?;
            x = combine.forward(op, y)?;
        }
        let skip = x.clone();
        let t = op.onnx("Mul", &[(&t).into(), Input::F32(1000.)], &[])?;
        let time = self.time.forward(op, t)?;
        let cond = if self.use_text {
            let mean = tokens.mean(op, &text)?;
            op.add(&time, &mean)?
        } else {
            time.clone()
        };
        let active = Activation::Silu.forward(op, cond)?;
        let shared = self
            .global
            .as_ref()
            .map(|v| v.forward(op, active.clone()))
            .transpose()?;
        let layout = Layout {
            heads: self.heads,
            rope,
            audio,
            text: tokens,
        };
        for block in &self.blocks {
            let params = match (&block.modulation, &shared) {
                (Modulation::Shared(table), Some(base)) => {
                    let offset = read_parameter(op, table, F)?;
                    op.add(base, &offset)?
                }
                (Modulation::Local(linear), None) => linear.forward(op, active.clone())?,
                _ => return Err(invalid("inconsistent adaptive normalization mode")),
            };
            let params = unsqueeze(op, &params, &[1])?;
            let [gate, scale, shift, ff_gate, ff_scale, ff_shift]: [Value; 6] =
                split_last(op, &params, &[d; 6])?
                    .try_into()
                    .map_err(|_| invalid("expected six modulation vectors"))?;
            let y = affine(op, &x, &shift, &scale, 1e-6)?;
            let y = layout.apply(op, &block.attention, y, None)?;
            x = residual(op, &x, &gate, y)?;
            let (q, k) = if let Some([a, b]) = &block.cross_norm {
                (a.forward(op, x.clone())?, b.forward(op, text.clone())?)
            } else {
                (x.clone(), text.clone())
            };
            let y = layout.apply(op, &block.cross, q, Some(k))?;
            x = op.add(&x, &y)?;
            let y = affine(op, &x, &ff_shift, &ff_scale, 1e-6)?;
            let y = block.ff.forward(op, y)?;
            x = residual(op, &x, &ff_gate, y)?;
        }
        if self.long_skip {
            x = op.add(&x, &skip)?;
        }
        let final_cond = if shared.is_some() || !self.use_text {
            active
        } else {
            Activation::Silu.forward(op, time)?
        };
        let [scale, shift] = modulate(op, &self.final_modulation, &final_cond, d)?;
        let y = affine(op, &x, &shift, &scale, self.epsilon)?;
        let y = self.output.forward(op, y)?;
        let y = layout.audio.mask(op, y)?;
        g.output("velocity", &y)?;
        g.finish()
    }
}
