//! Packed-QKV patch transformer with checkpoint-precision residual branches.
use super::{raster_mlp_projector::RasterMlpProjector, raster_patch_stem::RasterPatchStem};
use crate::{
    MobiusError, Result,
    builder::{GraphBuilder, Input, Limits, Module, OpBuilder, Parameter, Value},
    models::grid_rotary_vision::round_source,
    nn::{Activation, LayerNorm, Linear, read_parameter, split_last},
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
    pub blocks: Vec<ScaledPatchBlock>,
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
        self.build_raster_graph(stem, Some(projector), limits)
    }

    fn build_raster_graph(
        &self,
        stem: &RasterPatchStem,
        projector: Option<&RasterMlpProjector>,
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
        let x = self.forward(op, x)?;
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
            if p.channels != self.hidden
                || p.dtype != self.dtype
                || stem.image_size.get() / stem.patch_size.get() != p.grid.get()
            {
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

    fn forward(&self, op: &mut OpBuilder<'_>, x: Value) -> Result<Value> {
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
                let k = op.transpose(&k, &[0, 1, 3, 2])?;
                let z = op.matmul(&q, &k)?;
                let z = round(op, z)?;
                let scale = (d as f64).sqrt().recip() as f32;
                let z = op.onnx("Mul", &[(&z).into(), scale.into()], &[])?;
                let z = round(op, z)?;
                let z = op.onnx("Softmax", &[(&z).into()], &[("axis", Attribute::Int(-1))])?;
                let z = round(op, z)?;
                let z = op.matmul(&z, &v)?;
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
                let z = Activation::GeluErf.forward(op, z)?;
                let z = round(op, z)?;
                let z = b.ffn_down.forward(op, z)?;
                let z = round(op, z)?;
                residual(op, &x, z, &b.ffn_scale)
            })?;
        }
        op.cast(&x, self.dtype)
    }
}
