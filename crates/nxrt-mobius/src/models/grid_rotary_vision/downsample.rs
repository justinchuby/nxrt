//! Axial packed vision with per-head RMS, learned downsampling and a gated projection.

use super::{
    AxialRmsNorm, F32, FrameGeometry, GatedVisionMlp, GridRotaryLayout, dim, invalid,
    linear_source, round_source,
};
use crate::{
    Result,
    builder::{GraphBuilder, Limits, Module, Parameter},
    nn::{self, Activation, LayerNorm, Linear},
};
use nxrt_ir::{DataType, Graph};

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
        let dtype = self.dtype;
        let raw = round_source(&mut op, raw, dtype)?;
        let mut x = linear_source(&mut op, &self.patch_projection, raw, dtype)?;
        for (index, b) in self.blocks.iter().enumerate() {
            x = op.with_scope(format!("blocks/{index}"), |op| {
                let y = b.attention_norm.forward_source(op, x.clone(), dtype)?;
                let qkv = linear_source(op, &b.qkv, y, dtype)?;
                let [q, k, v] = g.split_qkv(op, &qkv, heads, head)?;
                let q = b.query_norm.forward_source(op, q, dtype)?;
                let k = b.key_norm.forward_source(op, k, dtype)?;
                let y = g.attend(op, [q, k, v], head, h, dtype)?;
                let y = linear_source(op, &b.attention_output, y, dtype)?;
                let x = op.add(&x, &y)?;
                let x = round_source(op, x, dtype)?;
                let y = b.mlp_norm.forward_source(op, x.clone(), dtype)?;
                let y = b.mlp.forward_source(op, y, dtype)?;
                let x = op.add(&x, &y)?;
                round_source(op, x, dtype)
            })?;
        }
        let normed = self.trunk_norm.forward_source(&mut op, x, dtype)?;
        let patches = op.reshape_to(&normed, &[-1, scale, scale, h])?;
        let patches = op.transpose(&patches, &[0, 3, 1, 2])?;
        let w = nn::read_parameter(&mut op, &self.downsample_weight, F32)?;
        let b = nn::read_parameter(&mut op, &self.downsample_bias, F32)?;
        let down = op.onnx("Conv", &[(&patches).into(), (&w).into(), (&b).into()], &[])?;
        let down = round_source(&mut op, down, dtype)?;
        let down = op.reshape_to(&down, &[-1, d])?;
        let projected = linear_source(&mut op, &self.merger_projection, down.clone(), dtype)?;
        let projected = self.merger_norm.forward(&mut op, projected)?;
        let projected = round_source(&mut op, projected, dtype)?;
        let projected = Activation::GeluErf.forward(&mut op, projected)?;
        let projected = round_source(&mut op, projected, dtype)?;
        let projected = self.merger_mlp.forward_source(&mut op, projected, dtype)?;
        let down = op.cast(&down, self.dtype)?;
        let projected = op.cast(&projected, self.dtype)?;
        graph.output("last_hidden_state", &down)?;
        graph.output("pooler_output", &projected)?;
        graph.finish()
    }
}
