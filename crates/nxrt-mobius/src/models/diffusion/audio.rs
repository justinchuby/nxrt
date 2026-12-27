//! Latent sequence denoisers with a variable number of audio frames.
use super::{flow::FlowActivation, invalid, unsqueeze};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    functional::{SdpaLayout, SdpaOptions, sdpa_with_window},
    models::{
        absolute_seq2seq::sequence_positions,
        dense::{Rotary, RotaryLayout},
        spatial_prompt_encoder::PromptAttention,
    },
    nn::{LayerNorm, Linear, Mlp, read_parameter},
};
use nxrt_ir::{Attribute, DataType, Graph};

const F: DataType = DataType::Float32;

pub struct AudioProjection {
    pub convolution: Parameter,
    pub linear: Linear,
}

fn residual_conv(op: &mut OpBuilder<'_>, x: Value, kernel: &Parameter) -> Result<Value> {
    let w = read_parameter(op, kernel, F)?;
    let y = op.onnx("Conv", &[(&x).into(), (&w).into()], &[])?;
    op.add(&x, &y)
}

impl AudioProjection {
    fn encode(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let x = residual_conv(op, x, &self.convolution)?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        self.linear.forward(op, x)
    }

    fn decode(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let x = self.linear.forward(op, x)?;
        let x = op.transpose(&x, &[0, 2, 1])?;
        residual_conv(op, x, &self.convolution)
    }
}

pub struct AudioFeedForward {
    pub up: Linear,
    pub down: Linear,
}
impl Module for AudioFeedForward {
    type Inputs = Value;
    type Outputs = Value;
    fn forward(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        let x = self.up.forward(op, x)?;
        let x = FlowActivation::SwiGlu.apply(op, x, self.down.input_width())?;
        self.down.forward(op, x)
    }
}

pub struct AudioBlock {
    pub norms: [LayerNorm; 3],
    pub attention: PromptAttention,
    pub cross: PromptAttention,
    pub ff: AudioFeedForward,
}

pub struct AudioTransformer {
    pub heads: usize,
    pub kv_heads: usize,
    pub channels: usize,
    pub global_width: usize,
    pub text_width: usize,
    pub input: AudioProjection,
    pub output: AudioProjection,
    pub time_frequencies: Parameter,
    pub time: Mlp,
    pub global: Mlp,
    pub text: Mlp,
    pub blocks: Vec<AudioBlock>,
}

fn concatenate(op: &mut OpBuilder<'_>, a: &Value, b: &Value, axis: i64) -> Result<Value> {
    op.onnx(
        "Concat",
        &[a.into(), b.into()],
        &[("axis", Attribute::Int(axis))],
    )
}

fn positions(op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
    let range = sequence_positions(op, x)?;
    let shape = op.onnx("Shape", &[x.into()], &[("end", Attribute::Int(2))])?;
    op.onnx("Expand", &[(&range).into(), (&shape).into()], &[])
}

fn audio_rows(op: &mut OpBuilder<'_>, x: &Value, prefix: i64) -> Result<Value> {
    op.onnx(
        "Slice",
        &[
            x.into(),
            Input::Ints(&[prefix]),
            Input::Ints(&[i64::MAX]),
            Input::Ints(&[1]),
        ],
        &[],
    )
}

fn attend(
    op: &mut OpBuilder<'_>,
    q: &Value,
    k: &Value,
    v: &Value,
    heads: usize,
    kv: usize,
    window: Option<[usize; 2]>,
) -> Result<Value> {
    sdpa_with_window(
        op,
        q,
        k,
        v,
        SdpaOptions {
            layout: SdpaLayout::Packed {
                query_heads: heads as i64,
                kv_heads: kv as i64,
            },
            mask: None,
            scale: None,
            right_aligned_causal: None,
        },
        window,
    )
}

fn fourier(op: &mut OpBuilder<'_>, t: &Value, frequency: &Value) -> Result<Value> {
    let t = unsqueeze(op, t, &[1])?;
    let scaled = op.onnx(
        "Mul",
        &[(&t).into(), Input::F32(std::f32::consts::TAU)],
        &[],
    )?;
    let angle = op.mul(&scaled, frequency)?;
    let cos = op.unary("Cos", &angle)?;
    let sin = op.unary("Sin", &angle)?;
    concatenate(op, &cos, &sin, 1)
}

impl AudioTransformer {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let d = self.input.linear.output_width();
        if self.kv_heads == 0
            || self.heads == 0
            || !self.heads.is_multiple_of(self.kv_heads)
            || !d.is_multiple_of(self.heads)
            || !(d / self.heads).is_multiple_of(4)
            || self.blocks.is_empty()
        {
            return Err(invalid("invalid audio head geometry or empty transformer"));
        }
        let mut g = GraphBuilder::new(limits);
        let b = g.symbol("batch")?;
        let frames = g.symbol("frames")?;
        let tokens = g.symbol("tokens")?;
        let x = g.input("sample", F, vec![b, self.channels.into(), frames])?;
        let t = g.input("timestep", F, vec![b])?;
        let global = g.input(
            "global_hidden_states",
            F,
            vec![b, 1.into(), self.global_width.into()],
        )?;
        let text = g.input(
            "encoder_hidden_states",
            F,
            vec![b, tokens, self.text_width.into()],
        )?;
        let op = &mut g.ops();
        let frequencies = read_parameter(op, &self.time_frequencies, F)?;
        let features = fourier(op, &t, &frequencies)?;
        let time = self.time.forward(op, features)?;
        let time = unsqueeze(op, &time, &[1])?;
        let global = self.global.forward(op, global)?;
        let prefix = op.add(&global, &time)?;
        let text = self.text.forward(op, text)?;
        let x = self.input.encode(op, x)?;
        let mut x = concatenate(op, &prefix, &x, 1)?;
        let rope = Rotary::new(
            d / self.heads / 2,
            10000.,
            1.,
            RotaryLayout::SplitHalves,
            None,
            1.,
        )?;
        let pos = positions(op, &x)?;
        let (cos, sin) = rope.phases(op, &pos)?;
        for layer in &self.blocks {
            let norm = layer.norms[0].forward(op, x.clone())?;
            let y = layer.attention.with_positions(
                op,
                [&norm, &norm, &norm],
                self.heads as i64,
                None,
                |op, v| rope.rotate(op, &v, &cos, &sin, self.heads),
            )?;
            x = op.add(&x, &y)?;
            let norm = layer.norms[1].forward(op, x.clone())?;
            let cross = &layer.cross;
            let q = cross.query.forward(op, norm)?;
            let k = cross.key.forward(op, text.clone())?;
            let v = cross.value.forward(op, text.clone())?;
            let y = attend(op, &q, &k, &v, self.heads, self.kv_heads, None)?;
            let y = cross.output.forward(op, y)?;
            x = op.add(&x, &y)?;
            let norm = layer.norms[2].forward(op, x.clone())?;
            let y = layer.ff.forward(op, norm)?;
            x = op.add(&x, &y)?;
        }
        let x = audio_rows(op, &x, 1)?;
        let y = self.output.decode(op, x)?;
        g.output("noise_pred", &y)?;
        g.finish()
    }
}
pub mod adaptive;
pub mod conditioned;
pub mod dual_time;
