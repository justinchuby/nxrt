//! Axial packed vision with per-head RMS, learned downsampling and a gated projection.

use super::{F32, FrameGeometry, GridRotaryLayout, dim, invalid, round_source};
use crate::{
    Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    nn::{self, Activation, LayerNorm, Linear},
};
use nxrt_ir::{DataType, Graph};

pub struct GatedVisionMlp {
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
    pub activation: Activation,
    pub clamp: f32,
}

pub struct AxialRmsNorm {
    pub weight: Parameter,
    pub epsilon: f32,
}

pub struct AxialRmsBlock {
    pub attention_norm: AxialRmsNorm,
    pub qkv: Linear,
    pub query_norm: AxialRmsNorm,
    pub key_norm: AxialRmsNorm,
    pub attention_output: Linear,
    pub mlp_norm: AxialRmsNorm,
    pub mlp: GatedVisionMlp,
}

pub struct AxialDownsampleTower {
    pub layout: GridRotaryLayout,
    pub theta: f32,
    pub dtype: DataType,
    pub patch_projection: Linear,
    pub blocks: Vec<AxialRmsBlock>,
    pub trunk_norm: AxialRmsNorm,
    pub downsample_weight: Parameter,
    pub downsample_bias: Parameter,
    pub merger_projection: Linear,
    pub merger_norm: LayerNorm,
    pub merger_mlp: GatedVisionMlp,
}

impl AxialDownsampleTower {
    pub fn build(&self, limits: Limits) -> Result<Graph> {
        let l = self.layout;
        let (h, heads, scale, d) = (
            dim(l.hidden_width)?,
            dim(l.heads)?,
            dim(l.spatial_merge)?,
            dim(l.output_width)?,
        );
        let head = h / heads;
        if h % heads != 0
            || head == 0
            || head % 4 != 0
            || scale.checked_mul(scale).is_none()
            || !self.theta.is_finite()
            || self.theta <= 0.
            || self.blocks.is_empty()
            || !matches!(self.dtype, F32 | DataType::Float16 | DataType::BFloat16)
        {
            return Err(invalid(
                "expected valid axial head geometry, theta, supported float storage, and nonempty blocks",
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        graph.set_name("axial_downsampled_vision");
        let patches = graph.symbol("patches")?;
        let items = graph.symbol("media_items")?;
        let raw = graph.input("hidden_states", F32, vec![patches, l.patch_width.into()])?;
        let grid = graph.input("grid_thw", DataType::Int64, vec![items, 3.into()])?;
        let mut op = graph.ops();
        let g = FrameGeometry::new(&mut op, &grid, scale, head, self.theta, false)?;
        let raw = self.round(&mut op, raw)?;
        let mut x = self.linear(&mut op, &self.patch_projection, raw)?;
        for (index, b) in self.blocks.iter().enumerate() {
            x = op.with_scope(format!("blocks/{index}"), |op| {
                let y = self.norm(op, &b.attention_norm, x.clone())?;
                let qkv = self.linear(op, &b.qkv, y)?;
                let [q, k, v] = g.split_qkv(op, &qkv, heads, head)?;
                let q = self.norm(op, &b.query_norm, q)?;
                let k = self.norm(op, &b.key_norm, k)?;
                let y = g.attend(op, [q, k, v], head, h, self.dtype)?;
                let y = self.linear(op, &b.attention_output, y)?;
                let x = op.add(&x, &y)?;
                let x = self.round(op, x)?;
                let y = self.norm(op, &b.mlp_norm, x.clone())?;
                let y = self.gated(op, &b.mlp, y)?;
                let x = op.add(&x, &y)?;
                self.round(op, x)
            })?;
        }
        let normed = self.norm(&mut op, &self.trunk_norm, x)?;
        let patches = op.reshape_to(&normed, &[-1, scale, scale, h])?;
        let patches = op.transpose(&patches, &[0, 3, 1, 2])?;
        let w = nn::read_parameter(&mut op, &self.downsample_weight, F32)?;
        let b = nn::read_parameter(&mut op, &self.downsample_bias, F32)?;
        let down = op.onnx("Conv", &[(&patches).into(), (&w).into(), (&b).into()], &[])?;
        let down = self.round(&mut op, down)?;
        let down = op.reshape_to(&down, &[-1, d])?;
        let projected = self.linear(&mut op, &self.merger_projection, down.clone())?;
        let projected = self.merger_norm.forward(&mut op, projected)?;
        let projected = self.round(&mut op, projected)?;
        let projected = Activation::GeluErf.forward(&mut op, projected)?;
        let projected = self.round(&mut op, projected)?;
        let projected = self.gated(&mut op, &self.merger_mlp, projected)?;
        let down = op.cast(&down, self.dtype)?;
        let projected = op.cast(&projected, self.dtype)?;
        graph.output("last_hidden_state", &down)?;
        graph.output("pooler_output", &projected)?;
        graph.finish()
    }

    fn round(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        round_source(op, x, self.dtype)
    }

    fn linear(&self, op: &mut OpBuilder<'_>, linear: &Linear, x: Value) -> Result<Value> {
        let x = linear.forward(op, x)?;
        self.round(op, x)
    }

    fn norm(&self, op: &mut OpBuilder<'_>, norm: &AxialRmsNorm, x: Value) -> Result<Value> {
        let x = nn::unit_rms_norm(op, &x, norm.epsilon)?;
        // The source rounds normalized rows before multiplying its learned scale.
        let x = self.round(op, x)?;
        let scale = nn::read_parameter(op, &norm.weight, F32)?;
        let x = op.mul(&x, &scale)?;
        self.round(op, x)
    }

    fn gated(&self, op: &mut OpBuilder<'_>, m: &GatedVisionMlp, x: Value) -> Result<Value> {
        let limit = m.clamp;
        if !limit.is_finite() || limit <= 0. {
            return Err(invalid(format!(
                "gated vision clamp {limit} must be finite and positive"
            )));
        }
        let g = self.linear(op, &m.gate, x.clone())?;
        let u = self.linear(op, &m.up, x)?;
        let g = op.onnx(
            "Clip",
            &[(&g).into(), Input::Missing, Input::F32(limit)],
            &[],
        )?;
        let u = op.onnx(
            "Clip",
            &[(&u).into(), Input::F32(-limit), Input::F32(limit)],
            &[],
        )?;
        let (g, u) = (self.round(op, g)?, self.round(op, u)?);
        let g = m.activation.forward(op, g)?;
        let g = self.round(op, g)?;
        let gu = op.mul(&g, &u)?;
        let gu = self.round(op, gu)?;
        self.linear(op, &m.down, gu)
    }
}
