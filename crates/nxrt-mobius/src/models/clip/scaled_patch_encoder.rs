//! Packed-QKV patch transformer with checkpoint-precision residual branches.
use super::{
    PatchGrid, RopeMode, VisionRope, build_2d_rope_tables,
    raster_mlp_projector::RasterMlpProjector, raster_patch_stem::RasterPatchStem,
};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    models::{
        grid_rotary_vision::{GridRotaryActivation, round_source},
        spatial_conv::RasterConvProjector,
    },
    nn::{LayerNorm, Linear, read_parameter, split_last},
};
use nxrt_ir::{Attribute, DataType, Graph};
use std::num::NonZeroUsize;

const F32: DataType = DataType::Float32;

pub struct ScaledPatchBlock {
    pub attention_norm: LayerNorm,
    pub qkv: Linear,
    pub attention_out: Linear,
    pub attention_scale: Parameter,
    pub ffn_norm: LayerNorm,
    pub ffn_up: Linear,
    pub ffn_down: Linear,
    pub ffn_scale: Parameter,
}

pub struct ScaledPatchEncoder {
    pub hidden: NonZeroUsize,
    pub heads: NonZeroUsize,
    pub dtype: DataType,
    pub attention: ScaledPatchAttention,
    pub activation: GridRotaryActivation,
    pub blocks: Vec<ScaledPatchBlock>,
}

pub enum ScaledPatchAttention {
    Eager,
    AxialSdpa { theta: f32 },
}

enum RasterReadout<'a> {
    Merge(&'a RasterMlpProjector),
    Conv(&'a RasterConvProjector),
}

impl RasterReadout<'_> {
    fn geometry(&self) -> ([usize; 2], usize, DataType) {
        match self {
            Self::Merge(p) => ([p.grid.get(); 2], p.channels.get(), p.dtype),
            Self::Conv(p) => (p.grid, p.channels, p.dtype),
        }
    }

    fn forward(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
        match self {
            Self::Merge(p) => p.forward(op, x),
            Self::Conv(p) => p.forward(op, x),
        }
    }
}

impl ScaledPatchEncoder {
    pub fn build_raster(&self, stem: &RasterPatchStem, limits: Limits) -> Result<Graph> {
        self.build_raster_graph(stem, None, limits)
    }

    pub fn build_projected_raster(
        &self,
        stem: &RasterPatchStem,
        projector: &RasterMlpProjector,
        limits: Limits,
    ) -> Result<Graph> {
        self.build_raster_graph(stem, Some(RasterReadout::Merge(projector)), limits)
    }

    pub fn build_conv_projected_raster(
        &self,
        stem: &RasterPatchStem,
        projector: &RasterConvProjector,
        limits: Limits,
    ) -> Result<Graph> {
        self.build_raster_graph(stem, Some(RasterReadout::Conv(projector)), limits)
    }

    fn build_raster_graph(
        &self,
        stem: &RasterPatchStem,
        projector: Option<RasterReadout<'_>>,
        limits: Limits,
    ) -> Result<Graph> {
        if stem.hidden != self.hidden.get() || stem.dtype != self.dtype {
            return Err(MobiusError::InvalidArgument(
                "raster stem and scaled patch encoder must agree on hidden width and dtype".into(),
            ));
        }
        let mut graph = GraphBuilder::new(limits);
        let tiles = graph.symbol("tiles")?;
        let image = stem.image_size.get();
        let input = graph.input(
            "pixel_values",
            F32,
            vec![tiles, stem.channels.into(), image.into(), image.into()],
        )?;
        let op = &mut graph.ops();
        let x = stem.forward(op, input)?;
        let grid = stem.image_size.get() / stem.patch_size;
        let x = self.forward(op, x, grid, stem.class_token.is_some())?;
        let patches = if stem.class_token.is_some() {
            op.onnx(
                "Slice",
                &[
                    (&x).into(),
                    Input::Ints(&[1]),
                    Input::Ints(&[i64::MAX]),
                    Input::Ints(&[1]),
                ],
                &[],
            )?
        } else {
            x.clone()
        };
        if let Some(p) = projector {
            let (projector_grid, channels, dtype) = p.geometry();
            if channels != self.hidden.get() || dtype != self.dtype || projector_grid != [grid; 2] {
                return Err(MobiusError::InvalidArgument(
                    "raster encoder and projector must agree on grid, hidden width and dtype"
                        .into(),
                ));
            }
            let y = op.with_scope("projector", |op| p.forward(op, patches))?;
            graph.output("projected_features", &y)?;
            return graph.finish();
        }
        graph.output("last_hidden_state", &x)?;
        graph.output("image_features", &patches)?;
        graph.finish()
    }

    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        x: Value,
        grid: usize,
        has_class: bool,
    ) -> Result<Value> {
        let invalid = || {
            MobiusError::InvalidArgument(
            "scaled patch encoder requires head-divisible hidden width, nonempty blocks and Float32 or BFloat16 states".into(),
        )
        };
        let hidden = self.hidden.get();
        let heads = self.heads.get();
        if !hidden.is_multiple_of(heads)
            || self.blocks.is_empty()
            || !matches!(self.dtype, F32 | DataType::BFloat16)
        {
            return Err(invalid());
        }
        let h = i64::try_from(hidden).map_err(|_| invalid())?;
        let nh = i64::try_from(heads).map_err(|_| invalid())?;
        let d = h / nh;
        let phases = match self.attention {
            ScaledPatchAttention::Eager => None,
            ScaledPatchAttention::AxialSdpa { theta } => {
                if d % 4 != 0 || !theta.is_finite() || theta <= 0. || has_class {
                    return Err(MobiusError::InvalidArgument(
                        "column-first axial SDPA requires finite positive theta, head width divisible by four and a patch-only grid".into(),
                    ));
                }
                let (cos, sin) = build_2d_rope_tables(
                    op,
                    PatchGrid::square(grid),
                    None,
                    d as usize,
                    theta,
                    true,
                    false,
                    false,
                    false,
                )?;
                Some(VisionRope::new(
                    op,
                    &x,
                    cos,
                    sin,
                    RopeMode::Interleaved,
                    d as usize,
                )?)
            }
        };
        let round = |op: &mut OpBuilder<'_>, x| round_source(op, x, self.dtype);
        let residual = |op: &mut OpBuilder<'_>, x: &Value, value: Value, scale: &Parameter| {
            let scale = read_parameter(op, scale, F32)?;
            let z = op.mul(&value, &scale)?;
            let z = round(op, z)?;
            let z = op.add(x, &z)?;
            round(op, z)
        };
        let mut x = op.cast(&x, F32)?;
        for (i, b) in self.blocks.iter().enumerate() {
            x = op.with_scope(format!("blocks/{i}"), |op| {
                let z = b.attention_norm.forward(op, x.clone())?;
                let z = round(op, z)?;
                let z = b.qkv.forward(op, z)?;
                let z = round(op, z)?;
                let qkv = split_last(op, &z, &[hidden; 3])?;
                let heads = |op: &mut OpBuilder<'_>, t| {
                    let z = op.reshape_to(t, &[0, 0, nh, d])?;
                    op.transpose(&z, &[0, 2, 1, 3])
                };
                let q = heads(op, &qkv[0])?;
                let k = heads(op, &qkv[1])?;
                let v = heads(op, &qkv[2])?;
                let scale = (d as f64).sqrt().recip() as f32;
                let z = if let Some(phases) = &phases {
                    let rotate = |op: &mut OpBuilder<'_>, x: &Value| {
                        let z = phases.rotate(op, x, nh, d)?;
                        round(op, z)
                    };
                    let q = rotate(op, &q)?;
                    let k = rotate(op, &k)?;
                    op.onnx(
                        "Attention",
                        &[(&q).into(), (&k).into(), (&v).into()],
                        &[("scale", Attribute::Float(scale))],
                    )?
                } else {
                    let k = op.transpose(&k, &[0, 1, 3, 2])?;
                    let z = op.matmul(&q, &k)?;
                    let z = round(op, z)?;
                    let z = op.onnx("Mul", &[(&z).into(), scale.into()], &[])?;
                    let z = round(op, z)?;
                    let z = op.onnx("Softmax", &[(&z).into()], &[("axis", Attribute::Int(-1))])?;
                    let z = round(op, z)?;
                    op.matmul(&z, &v)?
                };
                let z = round(op, z)?;
                let z = op.transpose(&z, &[0, 2, 1, 3])?;
                let z = op.reshape_to(&z, &[0, 0, h])?;
                let z = b.attention_out.forward(op, z)?;
                let z = round(op, z)?;
                let x = residual(op, &x, z, &b.attention_scale)?;
                let z = b.ffn_norm.forward(op, x.clone())?;
                let z = round(op, z)?;
                let z = b.ffn_up.forward(op, z)?;
                let z = round(op, z)?;
                let z = self.activation.forward_source(op, z, self.dtype)?;
                let z = b.ffn_down.forward(op, z)?;
                let z = round(op, z)?;
                residual(op, &x, z, &b.ffn_scale)
            })?;
        }
        op.cast(&x, self.dtype)
    }
}
