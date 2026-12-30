//! Zero-padded causal synthesis with per-frame spatial attention and learned
//! temporal upsampling. Only the initial frame bypasses each temporal filter.
use super::*;

impl VolumeFilter {
    fn causal(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        x: &Value,
        halo: i64,
    ) -> Result<Value> {
        let w = read_parameter(op, &self.weight, ctx.dtype)?;
        let b = read_parameter(op, &self.bias, ctx.dtype)?;
        op.onnx(
            "Conv",
            &[x.into(), (&w).into(), (&b).into()],
            &[("pads", Attribute::Ints(vec![2, halo, halo, 0, halo, halo]))],
        )
    }
}

/// Channel L2 normalization with an epsilon floor on the norm, followed by
/// the square root of the width and a learned gain.
pub struct ChannelGain {
    pub gamma: Parameter,
    pub channels: usize,
}

impl ChannelGain {
    fn apply(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        let norm = op.onnx("ReduceL2", &[x.into(), Input::Ints(&[1])], &[])?;
        let denom = op.onnx("Max", &[(&norm).into(), 1e-12f32.into()], &[])?;
        let unit = op.div(x, &denom)?;
        let scaled = op.onnx(
            "Mul",
            &[(&unit).into(), (self.channels as f32).sqrt().into()],
            &[],
        )?;
        let gamma = read_parameter(op, &self.gamma, DataType::Float32)?;
        op.mul(&scaled, &gamma)
    }
    fn activate(&self, op: &mut OpBuilder<'_>, x: &Value) -> Result<Value> {
        let y = self.apply(op, x)?;
        Activation::Silu.forward(op, y)
    }
}

pub struct CausalResidual {
    pub layers: [(ChannelGain, VolumeFilter); 2],
    pub shortcut: Option<VolumeFilter>,
}
impl CausalResidual {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        x: &Value,
    ) -> Result<Value> {
        let mut y = x.clone();
        for (gain, filter) in &self.layers {
            y = gain.activate(op, &y)?;
            y = filter.causal(op, ctx, &y, 1)?;
        }
        if let Some(shortcut) = &self.shortcut {
            let skip = shortcut.apply(op, ctx, x, false)?;
            op.add(&skip, &y)
        } else {
            op.add(x, &y)
        }
    }
}

pub struct FrameAttention {
    pub norm: ChannelGain,
    pub qkv: SpatialProjection,
    pub output: SpatialProjection,
}

impl FrameAttention {
    fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        x: &Value,
        extent: [i64; 3],
    ) -> Result<Value> {
        let [t, h, w] = extent;
        let c = self.norm.channels;
        let pixels = h
            .checked_mul(w)
            .ok_or_else(|| invalid("video raster overflow"))?;
        let x4 = raster(op, x, extent, c)?;
        let y = self.norm.apply(op, &x4)?;
        let (qkv, width) = ctx.conv(op, &self.qkv, &y, c, 1)?;
        if c.checked_mul(3) != Some(width) {
            return Err(invalid("expected three frame attention projections"));
        }
        let qkv = op.reshape_to(&qkv, &[t, 1, width as i64, pixels])?;
        let qkv = op.transpose(&qkv, &[0, 1, 3, 2])?;
        let qkv = op.onnx_multi(
            "Split",
            3,
            &[(&qkv).into()],
            &[
                ("axis", Attribute::Int(3)),
                ("num_outputs", Attribute::Int(3)),
            ],
        )?;
        let attn = op.onnx(
            "Attention",
            &[(&qkv[0]).into(), (&qkv[1]).into(), (&qkv[2]).into()],
            &[],
        )?;
        let attn = op.transpose(&attn, &[0, 1, 3, 2])?;
        let attn = op.reshape_to(&attn, &[t, c as i64, h, w])?;
        let (y, out) = ctx.conv(op, &self.output, &attn, c, 1)?;
        if out != c {
            return Err(invalid("expected frame attention to preserve channels"));
        }
        let y = op.add(&x4, &y)?;
        volume(op, &y, extent, c)
    }
}

pub struct CausalStage {
    pub blocks: Vec<CausalResidual>,
    pub channels: usize,
    pub temporal: Option<VolumeFilter>,
    pub spatial: Option<SpatialProjection>,
}

pub struct CausalDecoder {
    pub latent: VolumeFilter,
    pub input: VolumeFilter,
    pub mid: [CausalResidual; 2],
    pub attention: FrameAttention,
    pub stages: Vec<CausalStage>,
    pub norm: ChannelGain,
    pub output: VolumeFilter,
}

impl CausalDecoder {
    pub fn forward(
        &self,
        op: &mut OpBuilder<'_>,
        ctx: &SpatialContext<'_>,
        latent: &Value,
        mut extent: [i64; 3],
    ) -> Result<Value> {
        if ctx.dtype != DataType::Float32
            || extent.iter().any(|&v| v <= 0)
            || self.stages.is_empty()
        {
            return Err(invalid(
                "expected positive FP32 video geometry and decoder stages",
            ));
        }
        let mut x = self.latent.apply(op, ctx, latent, false)?;
        x = self.input.causal(op, ctx, &x, 1)?;
        x = self.mid[0].forward(op, ctx, &x)?;
        x = self.attention.forward(op, ctx, &x, extent)?;
        x = self.mid[1].forward(op, ctx, &x)?;
        let twice = |v: i64| {
            v.checked_mul(2)
                .ok_or_else(|| invalid("video dimension overflow"))
        };
        for stage in &self.stages {
            for block in &stage.blocks {
                x = block.forward(op, ctx, &x)?;
            }
            let [t, h, w] = extent;
            if let Some(filter) = &stage.temporal
                && t > 1
            {
                // The temporal convolution starts with an empty cache on the
                // second frame. Its output channels contain two ordered phases.
                let head = slice_axis(op, &x, 0, 1, 2)?;
                let tail = slice_axis(op, &x, 1, t, 2)?;
                let y = filter.causal(op, ctx, &tail, 0)?;
                let c = stage.channels as i64;
                let y = op.reshape_to(&y, &[2, c, t - 1, h, w])?;
                let y = op.transpose(&y, &[1, 2, 0, 3, 4])?;
                let y = op.reshape_to(&y, &[1, c, twice(t - 1)?, h, w])?;
                x = op.onnx(
                    "Concat",
                    &[(&head).into(), (&y).into()],
                    &[("axis", Attribute::Int(2))],
                )?;
                extent[0] = twice(t)? - 1;
            }
            if let Some(layer) = &stage.spatial {
                x = enlarge(op, &x, extent[0], false)?;
                extent[1] = twice(h)?;
                extent[2] = twice(w)?;
                let y = raster(op, &x, extent, stage.channels)?;
                let (y, out) = ctx.conv(op, layer, &y, stage.channels, 3)?;
                x = volume(op, &y, extent, out)?;
            }
        }
        x = self.norm.activate(op, &x)?;
        x = self.output.causal(op, ctx, &x, 1)?;
        op.onnx("Clip", &[(&x).into(), (-1f32).into(), 1f32.into()], &[])
    }
}
